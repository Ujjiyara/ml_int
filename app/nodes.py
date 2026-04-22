import re
from typing import List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import require_google_key, settings
from app.prompts import (
    ASK_EMAIL_PROMPT,
    ASK_NAME_PROMPT,
    ASK_PLATFORM_PROMPT,
    BASE_SYSTEM_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    LEAD_CAPTURED_PROMPT,
    RAG_CONTEXT_INJECTION,
    REASK_EMAIL_PROMPT,
    REASK_NAME_PROMPT,
    REASK_PLATFORM_PROMPT,
)
from app.rag import get_runtime_retriever, retrieve_context
from app.state import AgentState
from app.tools import mock_lead_capture


KNOWN_PLATFORMS = [
    "YouTube",
    "Instagram",
    "TikTok",
    "Facebook",
    "Twitter/X",
    "Twitch",
    "LinkedIn",
    "Other",
]


_llm_cache: Optional[ChatGoogleGenerativeAI] = None


def get_llm() -> ChatGoogleGenerativeAI:
    global _llm_cache
    if _llm_cache is None:
        _llm_cache = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=require_google_key(),
            temperature=0.2,
        )
    return _llm_cache


def get_last_human_message(messages: List[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content.strip()
    return ""


def format_last_n_turns(messages: List[BaseMessage], n: int = 3) -> str:
    recent = messages[-(n * 2) :]
    lines = []
    for msg in recent:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines) if lines else "No conversation history."


def _normalize_intent(intent: str) -> str:
    value = intent.strip().lower()
    if value in {"greeting", "inquiry", "high_intent"}:
        return value
    return "unknown"


def classify_intent_rule(user_message: str) -> str:
    message = user_message.strip().lower()
    if not message:
        return "unknown"

    high_intent_terms = [
        "sign me up",
        "sign up",
        "get started",
        "i want to try",
        "i want pro",
        "ready to buy",
        "purchase",
        "subscribe",
        "upgrade",
        "start using",
        "want to try",
        "i'm ready",
        "im ready",
    ]
    if any(term in message for term in high_intent_terms):
        return "high_intent"

    greeting_terms = ["hi", "hello", "hey", "good morning", "good evening", "how are you"]
    if any(term in message for term in greeting_terms) and len(message.split()) <= 8:
        return "greeting"

    inquiry_terms = [
        "price",
        "pricing",
        "cost",
        "plan",
        "feature",
        "refund",
        "support",
        "cancel",
        "resolution",
        "difference",
    ]
    if "?" in message or any(term in message for term in inquiry_terms):
        return "inquiry"

    return "unknown"


def classify_intent(user_message: str, conversation_history: str) -> str:
    heuristic_intent = classify_intent_rule(user_message)

    prompt = INTENT_CLASSIFICATION_PROMPT.format(
        user_message=user_message,
        conversation_history=conversation_history,
    )

    try:
        response = get_llm().invoke(prompt)
        intent = _normalize_intent(response.content)
        if intent != "unknown":
            return intent
    except Exception:
        pass

    if heuristic_intent != "unknown":
        return heuristic_intent
    return "inquiry"


def _render_prompt(prompt: str, fallback: str) -> str:
    try:
        return get_llm().invoke(prompt).content.strip()
    except Exception:
        return fallback


def _chat_reply(system_prompt: str, messages: List[BaseMessage], fallback: str) -> str:
    try:
        response = get_llm().invoke([SystemMessage(content=system_prompt)] + messages)
        return response.content.strip()
    except Exception:
        return fallback


def _fallback_responder_text(state: AgentState) -> str:
    intent = state["intent"]

    if intent == "greeting":
        return "Hi! I can help with AutoStream pricing, plans, and policies."

    if intent == "inquiry":
        if state["rag_context"]:
            return (
                "Here is what I found in the AutoStream knowledge base. "
                "Basic is $29/month for 10 videos up to 720p, while Pro is $79/month "
                "with unlimited videos, 4K, and AI captions."
            )
        return "I can help with pricing, features, and policies. What would you like to know?"

    if intent == "high_intent":
        return "Awesome, I can get you set up. To start, could you share your full name?"

    return "Happy to help. Could you share a bit more about what you need?"


def build_system_prompt(state: AgentState) -> str:
    if state["intent"] == "inquiry" and state["rag_context"]:
        return (
            BASE_SYSTEM_PROMPT
            + "\n\n"
            + RAG_CONTEXT_INJECTION.format(rag_context=state["rag_context"])
        )
    return BASE_SYSTEM_PROMPT


def intent_node(state: AgentState) -> dict:
    last_human_message = get_last_human_message(state["messages"])
    conversation_history = format_last_n_turns(state["messages"], n=3)
    intent = classify_intent(last_human_message, conversation_history)

    return {
        "intent": intent,
        "turn_count": state["turn_count"] + 1,
    }


def rag_node(state: AgentState) -> dict:
    query = get_last_human_message(state["messages"])

    try:
        retriever = get_runtime_retriever()
        context = retrieve_context(query, retriever)
    except Exception:
        context = ""

    return {"rag_context": context}


def responder_node(state: AgentState) -> dict:
    if state["intent"] == "high_intent" and state["collection_step"] == "idle":
        ask_name = _render_prompt(
            ASK_NAME_PROMPT,
            fallback="That sounds great! I would love to get you set up. Could you share your full name?",
        )
        return {
            "messages": state["messages"] + [AIMessage(content=ask_name)],
            "collection_step": "name",
            "rag_context": "",
        }

    system_prompt = build_system_prompt(state)
    reply = _chat_reply(
        system_prompt=system_prompt,
        messages=state["messages"],
        fallback=_fallback_responder_text(state),
    )

    return {
        "messages": state["messages"] + [AIMessage(content=reply)],
        "rag_context": "",
    }


def _extract_name_with_regex(text: str) -> Optional[str]:
    patterns = [
        r"(?:my name is|i am|i'm|this is)\s+([a-zA-Z][a-zA-Z'\- ]{1,60})",
        r"name\s*[:\-]\s*([a-zA-Z][a-zA-Z'\- ]{1,60})",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return " ".join(match.group(1).split()).title()

    candidate = text.strip().strip(".,!")
    words = candidate.split()
    if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z][A-Za-z'\-]*$", w) for w in words):
        return " ".join(words).title()

    return None


def _extract_name_with_llm(text: str) -> Optional[str]:
    prompt = (
        "Extract the person's full name from this user message. "
        "Return only the name or NOT_FOUND.\n\n"
        f"User message: {text}"
    )

    candidate = _render_prompt(prompt, fallback="NOT_FOUND").strip()
    if candidate.upper() == "NOT_FOUND" or not candidate:
        return None
    return candidate


def extract_name(text: str) -> Optional[str]:
    name = _extract_name_with_regex(text)
    if name:
        return name
    return _extract_name_with_llm(text)


def extract_email_regex(text: str) -> Optional[str]:
    match = re.search(r"[\w\.-]+@[\w\.-]+\.\w{2,}", text)
    if not match:
        return None
    return match.group(0).strip().lower()


def extract_platform(text: str, known_platforms: List[str]) -> Optional[str]:
    normalized = text.strip().lower()

    alias_map = {
        "youtube": "YouTube",
        "yt": "YouTube",
        "instagram": "Instagram",
        "insta": "Instagram",
        "tiktok": "TikTok",
        "tik tok": "TikTok",
        "facebook": "Facebook",
        "twitter": "Twitter/X",
        "x": "Twitter/X",
        "twitter/x": "Twitter/X",
        "twitch": "Twitch",
        "linkedin": "LinkedIn",
        "other": "Other",
    }

    for alias, canonical in alias_map.items():
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            return canonical

    prompt = (
        "Choose the best matching platform from this list: "
        f"{', '.join(known_platforms)}. "
        "Return only one platform name from the list or NOT_FOUND.\n\n"
        f"User message: {text}"
    )
    extracted = _render_prompt(prompt, fallback="NOT_FOUND").strip()

    for platform in known_platforms:
        if extracted.lower() == platform.lower():
            return platform

    return None


def collect_name_node(state: AgentState) -> dict:
    last_message = get_last_human_message(state["messages"])
    extracted = extract_name(last_message)

    if extracted and extracted.upper() != "NOT_FOUND":
        new_lead_info = {**state["lead_info"], "name": extracted}
        reply = _render_prompt(
            ASK_EMAIL_PROMPT.format(name=extracted),
            fallback=f"Great, thanks {extracted}! What is the best email address to reach you at?",
        )
        return {
            "lead_info": new_lead_info,
            "collection_step": "email",
            "messages": state["messages"] + [AIMessage(content=reply)],
        }

    reply = _render_prompt(
        REASK_NAME_PROMPT,
        fallback="Could you share your full name so I can continue?",
    )
    return {"messages": state["messages"] + [AIMessage(content=reply)]}


def collect_email_node(state: AgentState) -> dict:
    last_message = get_last_human_message(state["messages"])
    email = extract_email_regex(last_message)

    if email:
        new_lead_info = {**state["lead_info"], "email": email}
        name = state["lead_info"].get("name", "there")
        reply = _render_prompt(
            ASK_PLATFORM_PROMPT.format(name=name),
            fallback=(
                "Perfect, thanks! Which platform are you primarily creating content for "
                "(for example YouTube, Instagram, TikTok, or Twitch)?"
            ),
        )
        return {
            "lead_info": new_lead_info,
            "collection_step": "platform",
            "messages": state["messages"] + [AIMessage(content=reply)],
        }

    reply = _render_prompt(
        REASK_EMAIL_PROMPT,
        fallback="Could you share a valid email address so I can continue?",
    )
    return {"messages": state["messages"] + [AIMessage(content=reply)]}


def collect_platform_node(state: AgentState) -> dict:
    last_message = get_last_human_message(state["messages"])
    platform = extract_platform(last_message, KNOWN_PLATFORMS)

    if platform:
        new_lead_info = {**state["lead_info"], "platform": platform}
        return {
            "lead_info": new_lead_info,
            "collection_step": "done",
        }

    reply = _render_prompt(
        REASK_PLATFORM_PROMPT.format(platforms=", ".join(KNOWN_PLATFORMS)),
        fallback=(
            "Could you tell me your main creator platform? "
            "Examples: YouTube, Instagram, TikTok, Twitch, or LinkedIn."
        ),
    )
    return {"messages": state["messages"] + [AIMessage(content=reply)]}


def lead_capture_node(state: AgentState) -> dict:
    if state["lead_captured"]:
        return {}

    info = state["lead_info"]
    missing = [field for field in ["name", "email", "platform"] if not info.get(field)]
    if missing:
        return {
            "messages": state["messages"]
            + [AIMessage(content="I still need a few details before I can finish setup.")]
        }

    mock_lead_capture(
        name=info["name"],
        email=info["email"],
        platform=info["platform"],
    )

    confirmation = _render_prompt(
        LEAD_CAPTURED_PROMPT.format(name=info["name"], platform=info["platform"]),
        fallback=(
            f"You are all set, {info['name']}! Our team will reach out at {info['email']} "
            "shortly to help you get started with AutoStream Pro."
        ),
    )

    return {
        "lead_captured": True,
        "collection_step": "idle",
        "messages": state["messages"] + [AIMessage(content=confirmation)],
    }
