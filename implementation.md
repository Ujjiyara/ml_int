# AutoStream Conversational AI Agent — Full Implementation Plan

**Assignment:** ServiceHive / Inflx — Social-to-Lead Agentic Workflow  
**Stack:** GPT-4o-mini · LangGraph · ChromaDB · Streamlit  
**Lead Capture:** Strict 3-step sequential collection  

---

## Table of Contents

1. [Project Architecture Overview](#1-project-architecture-overview)
2. [Folder & File Structure](#2-folder--file-structure)
3. [Knowledge Base Design](#3-knowledge-base-design)
4. [LangGraph State Schema](#4-langgraph-state-schema)
5. [State Machine — Nodes & Edges](#5-state-machine--nodes--edges)
6. [RAG Pipeline (ChromaDB)](#6-rag-pipeline-chromadb)
7. [Intent Classification System](#7-intent-classification-system)
8. [Lead Collection Flow (Strict 3-Step)](#8-lead-collection-flow-strict-3-step)
9. [Prompt Engineering Strategy](#9-prompt-engineering-strategy)
10. [Streamlit UI Design](#10-streamlit-ui-design)
11. [Mock Tool — Lead Capture](#11-mock-tool--lead-capture)
12. [Config & Environment](#12-config--environment)
13. [requirements.txt](#13-requirementstxt)
14. [README.md Content Plan](#14-readmemd-content-plan)
15. [WhatsApp Webhook Architecture](#15-whatsapp-webhook-architecture)
16. [Testing Strategy](#16-testing-strategy)
17. [Implementation Order (Step-by-Step)](#17-implementation-order-step-by-step)

---

## 1. Project Architecture Overview

### High-Level Data Flow

```
User Input (Streamlit)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│                    LangGraph Agent Graph                    │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │   INTENT     │───▶│     RAG      │───▶│  RESPONDER   │  │
│  │  CLASSIFIER  │    │  RETRIEVER   │    │    NODE      │  │
│  └──────┬───────┘    └──────────────┘    └──────────────┘  │
│         │                                                   │
│         │ (high_intent)                                     │
│         ▼                                                   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │   COLLECT    │───▶│   COLLECT    │───▶│   COLLECT    │  │
│  │    NAME      │    │    EMAIL     │    │   PLATFORM   │  │
│  └──────────────┘    └──────────────┘    └──────┬───────┘  │
│                                                  │          │
│                                         ┌────────▼───────┐ │
│                                         │  LEAD CAPTURE  │ │
│                                         │  (Mock API)    │ │
│                                         └────────────────┘ │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
   Response → Streamlit UI (chat bubble)
```

### Why LangGraph?

LangGraph gives us an **explicit, inspectable state machine** rather than a black-box agent loop. This matters here because:

- Lead collection is a **multi-step, ordered flow** — we must guarantee name → email → platform sequence without deviation.
- Each conversation turn changes the graph's routing (greeting vs. inquiry vs. high-intent), which maps perfectly to conditional edges.
- State is a plain `TypedDict` — easy to persist in Streamlit's `session_state` across re-renders.
- We can add new nodes (e.g., objection handling, upsell) later without touching existing logic.

---

## 2. Folder & File Structure

```
autostream-agent/
│
├── app/
│   ├── __init__.py
│   ├── config.py            # Env vars, constants, ChromaDB path
│   ├── state.py             # AgentState TypedDict definition
│   ├── prompts.py           # All LLM prompt templates (centralized)
│   ├── rag.py               # ChromaDB init, ingestion, retrieval
│   ├── nodes.py             # All LangGraph node functions
│   ├── edges.py             # All conditional edge functions
│   ├── tools.py             # mock_lead_capture() tool
│   └── agent.py             # Graph assembly + compilation
│
├── knowledge_base/
│   └── autostream_kb.md     # The single source-of-truth knowledge file
│
├── ui/
│   └── streamlit_app.py     # Full Streamlit chat interface
│
├── chroma_db/               # Auto-created by ChromaDB at runtime (gitignored)
│
├── scripts/
│   └── ingest_kb.py         # One-time script to ingest KB into ChromaDB
│
├── tests/
│   ├── test_intent.py       # Unit tests for intent classifier
│   ├── test_rag.py          # Unit tests for retrieval accuracy
│   └── test_lead_flow.py    # Integration test for full lead collection
│
├── .env.example             # Template for required env vars
├── .gitignore
├── requirements.txt
└── README.md
```

### File Responsibilities (Summary)

| File | Responsibility |
|---|---|
| `state.py` | Single source of truth for all state fields |
| `prompts.py` | All prompt strings in one place — easy to tune |
| `rag.py` | ChromaDB client, embed + store, similarity search |
| `nodes.py` | Pure functions: input = state, output = state patch |
| `edges.py` | Pure functions: input = state, output = next node name |
| `tools.py` | `mock_lead_capture()` + any future tool functions |
| `agent.py` | Wires nodes + edges into a compiled LangGraph |
| `streamlit_app.py` | UI only — calls `agent.py`, renders chat |

---

## 3. Knowledge Base Design

### File: `knowledge_base/autostream_kb.md`

The markdown file is the **single source of truth**. It is read once at startup, chunked, embedded, and stored in ChromaDB. After initial ingestion, the markdown file itself is not read during agent operation — all retrieval goes through ChromaDB.

```markdown
# AutoStream Knowledge Base

## Product Plans

### Basic Plan
- Price: $29/month
- Videos: 10 videos per month
- Resolution: Up to 720p
- Support: Standard email support
- AI Captions: Not included

### Pro Plan
- Price: $79/month
- Videos: Unlimited videos per month
- Resolution: Up to 4K
- Support: 24/7 live support
- AI Captions: Included

## Pricing Comparison

| Feature         | Basic Plan | Pro Plan   |
|-----------------|------------|------------|
| Monthly Price   | $29        | $79        |
| Videos/Month    | 10         | Unlimited  |
| Resolution      | 720p       | 4K         |
| AI Captions     | No         | Yes        |
| 24/7 Support    | No         | Yes        |

## Company Policies

### Refund Policy
- Refunds are available within the first 7 days of purchase.
- After 7 days, no refunds will be issued.
- Refund requests must be submitted via email to support@autostream.io.

### Support Policy
- 24/7 live support is exclusively available to Pro plan subscribers.
- Basic plan users have access to email support during business hours.

### Cancellation Policy
- Users can cancel their subscription at any time.
- Cancellation takes effect at the end of the current billing cycle.
- No partial refunds are issued for unused days after the 7-day window.

## About AutoStream
AutoStream is a SaaS platform providing automated video editing tools 
for content creators. It is designed for YouTubers, Instagram creators, 
TikTokers, and any video-first content professional.
```

### Chunking Strategy

Chunks are split at the `##` and `###` heading level using LangChain's `MarkdownHeaderTextSplitter`. This preserves semantic coherence — a chunk about "Pro Plan" will always contain the full Pro Plan details, not half a table.

- **Chunk size:** ~300 tokens max per chunk
- **Overlap:** 50 tokens (catches cross-chunk context like price comparisons)
- **Metadata stored per chunk:** `{source: "autostream_kb.md", section: "Pro Plan"}`

---

## 4. LangGraph State Schema

### File: `app/state.py`

```python
from typing import TypedDict, Optional, List, Literal
from langchain_core.messages import BaseMessage

class LeadInfo(TypedDict, total=False):
    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]

class AgentState(TypedDict):
    # Core conversation history — full list of HumanMessage / AIMessage objects
    messages: List[BaseMessage]

    # Classified intent of the LATEST user turn
    # "greeting"    → casual hello/how are you
    # "inquiry"     → asking about product, pricing, features, policies
    # "high_intent" → explicitly wants to sign up, try, or purchase
    intent: Literal["greeting", "inquiry", "high_intent", "unknown"]

    # RAG context string injected from ChromaDB retrieval
    # Empty string if intent is not "inquiry"
    rag_context: str

    # Lead collection fields — populated one at a time during strict 3-step flow
    lead_info: LeadInfo

    # Controls which field to ask for next in the strict 3-step flow
    # "name" → "email" → "platform" → "done"
    collection_step: Literal["name", "email", "platform", "done", "idle"]

    # True once mock_lead_capture() has been called successfully
    lead_captured: bool

    # Running count of conversation turns (for memory trimming if needed)
    turn_count: int
```

### Why These Fields?

- `messages`: LangGraph natively supports message lists. Full history is passed to the LLM every turn (GPT-4o-mini's context window is large enough for 5–6 turns easily).
- `intent`: Computed fresh every turn. Drives which path the graph takes via conditional edges.
- `rag_context`: Populated only when needed (inquiry turns), injected into the responder prompt as additional context. Empty otherwise — avoids polluting the prompt with irrelevant KB content.
- `lead_info`: A partial dict. At each collection step, we check what's missing. The extractor node fills in one field per turn.
- `collection_step`: Explicitly tracks where we are in the 3-step flow. This prevents the LLM from skipping steps or re-asking already-answered questions.
- `lead_captured`: Boolean gate — prevents calling `mock_lead_capture()` more than once.

---

## 5. State Machine — Nodes & Edges

### Graph Diagram

```
                    START
                      │
                      ▼
              ┌───────────────┐
              │  intent_node  │  ← classifies every user turn
              └───────┬───────┘
                      │
          ┌───────────┼────────────┐
          │           │            │
          ▼           ▼            ▼
    (greeting)   (inquiry)   (high_intent / collection_step != idle)
          │           │            │
          │      ┌────▼────┐       │
          │      │rag_node │       │
          │      └────┬────┘       │
          │           │            │
          └─────┐     │     ┌──────┘
                ▼     ▼     ▼
           ┌────────────────────┐
           │   responder_node   │  ← generates final reply
           └─────────┬──────────┘
                     │
                     │  (if collection_step == "name")
                     ▼
            ┌────────────────┐
            │ collect_name   │
            └───────┬────────┘
                    │  (user provides name)
                    ▼
            ┌────────────────┐
            │ collect_email  │
            └───────┬────────┘
                    │  (user provides email)
                    ▼
            ┌──────────────────┐
            │ collect_platform │
            └───────┬──────────┘
                    │  (user provides platform)
                    ▼
            ┌──────────────────┐
            │  lead_capture    │ ← calls mock_lead_capture()
            └───────┬──────────┘
                    │
                   END
```

### Node Definitions

#### Node 1: `intent_node` — `app/nodes.py`

**Input:** Full `AgentState`  
**Output:** `{"intent": "greeting" | "inquiry" | "high_intent"}`

This node makes a **separate, lightweight LLM call** (not the main response call). It uses a tight system prompt with explicit few-shot examples and asks GPT-4o-mini to return a single label. No other text.

```python
def intent_node(state: AgentState) -> dict:
    last_human_message = get_last_human_message(state["messages"])
    
    prompt = INTENT_CLASSIFICATION_PROMPT.format(
        user_message=last_human_message,
        conversation_history=format_last_n_turns(state["messages"], n=3)
    )
    
    response = llm.invoke(prompt)  # Returns "greeting" / "inquiry" / "high_intent"
    intent = response.content.strip().lower()
    
    return {"intent": intent, "turn_count": state["turn_count"] + 1}
```

#### Node 2: `rag_node` — `app/nodes.py`

**Input:** `AgentState` (uses `messages` to form the query)  
**Output:** `{"rag_context": "<retrieved text>"}`  
**Triggered only when:** `intent == "inquiry"`

```python
def rag_node(state: AgentState) -> dict:
    query = get_last_human_message(state["messages"])
    results = retriever.similarity_search(query, k=3)
    
    context = "\n\n---\n\n".join([doc.page_content for doc in results])
    return {"rag_context": context}
```

#### Node 3: `responder_node` — `app/nodes.py`

**Input:** Full `AgentState` (uses `intent`, `rag_context`, `messages`)  
**Output:** `{"messages": state["messages"] + [AIMessage(content=reply)]}`

This is the main LLM call. The system prompt changes depending on `intent`:
- `greeting` → warm, brief response
- `inquiry` → inject `rag_context` into system prompt
- `high_intent` → warm response + transition to lead collection (sets `collection_step = "name"`)

```python
def responder_node(state: AgentState) -> dict:
    system_prompt = build_system_prompt(state)
    messages_for_llm = [SystemMessage(content=system_prompt)] + state["messages"]
    
    response = llm.invoke(messages_for_llm)
    new_messages = state["messages"] + [response]
    
    # If high_intent and collection not yet started, begin collection
    if state["intent"] == "high_intent" and state["collection_step"] == "idle":
        return {"messages": new_messages, "collection_step": "name"}
    
    return {"messages": new_messages}
```

#### Node 4: `collect_name_node` — `app/nodes.py`

**Input:** Full `AgentState`  
**Output:** Populates `lead_info["name"]`, advances `collection_step` to `"email"`

This node uses a **targeted extraction LLM call**: "Given this user message, extract the person's full name. Return only the name or 'NOT_FOUND'."

```python
def collect_name_node(state: AgentState) -> dict:
    last_message = get_last_human_message(state["messages"])
    
    extracted = extract_field(last_message, field="full name")
    
    if extracted and extracted != "NOT_FOUND":
        new_lead_info = {**state["lead_info"], "name": extracted}
        # Generate acknowledgement + ask for email
        reply = llm.invoke(ASK_EMAIL_PROMPT.format(name=extracted))
        return {
            "lead_info": new_lead_info,
            "collection_step": "email",
            "messages": state["messages"] + [AIMessage(content=reply.content)]
        }
    else:
        # Re-ask politely
        reply = llm.invoke(REASK_NAME_PROMPT)
        return {"messages": state["messages"] + [AIMessage(content=reply.content)]}
```

#### Node 5: `collect_email_node` — `app/nodes.py`

Same pattern as `collect_name_node` but:
- Extracts email using a **regex validator** (not just LLM — regex is more reliable for email format)
- If regex fails → re-ask
- If regex passes → store, advance to `"platform"`

```python
def collect_email_node(state: AgentState) -> dict:
    last_message = get_last_human_message(state["messages"])
    
    email = extract_email_regex(last_message)  # returns None if invalid
    
    if email:
        new_lead_info = {**state["lead_info"], "email": email}
        reply = llm.invoke(ASK_PLATFORM_PROMPT.format(
            name=state["lead_info"].get("name", "")
        ))
        return {
            "lead_info": new_lead_info,
            "collection_step": "platform",
            "messages": state["messages"] + [AIMessage(content=reply.content)]
        }
    else:
        reply = llm.invoke(REASK_EMAIL_PROMPT)
        return {"messages": state["messages"] + [AIMessage(content=reply.content)]}
```

#### Node 6: `collect_platform_node` — `app/nodes.py`

- Extracts platform from a known list: `["YouTube", "Instagram", "TikTok", "Facebook", "Twitter/X", "Twitch", "LinkedIn", "Other"]`
- Uses LLM extraction with the list as context
- On success → advance `collection_step` to `"done"`

```python
KNOWN_PLATFORMS = ["YouTube", "Instagram", "TikTok", "Facebook", 
                   "Twitter/X", "Twitch", "LinkedIn", "Other"]

def collect_platform_node(state: AgentState) -> dict:
    last_message = get_last_human_message(state["messages"])
    
    platform = extract_platform(last_message, KNOWN_PLATFORMS)
    
    if platform:
        new_lead_info = {**state["lead_info"], "platform": platform}
        return {
            "lead_info": new_lead_info,
            "collection_step": "done",
            "messages": state["messages"]  # lead_capture_node will reply
        }
    else:
        reply = llm.invoke(REASK_PLATFORM_PROMPT.format(platforms=KNOWN_PLATFORMS))
        return {"messages": state["messages"] + [AIMessage(content=reply.content)]}
```

#### Node 7: `lead_capture_node` — `app/nodes.py`

**Triggered only when:** `collection_step == "done"` and `lead_captured == False`

```python
def lead_capture_node(state: AgentState) -> dict:
    info = state["lead_info"]
    
    # Call the mock tool
    result = mock_lead_capture(
        name=info["name"],
        email=info["email"],
        platform=info["platform"]
    )
    
    # Generate a warm confirmation message
    confirmation = LEAD_CAPTURED_PROMPT.format(
        name=info["name"],
        plan="Pro",  # derived from conversation context
        platform=info["platform"]
    )
    reply = llm.invoke(confirmation)
    
    return {
        "lead_captured": True,
        "messages": state["messages"] + [AIMessage(content=reply.content)]
    }
```

### Conditional Edge Definitions — `app/edges.py`

```python
def route_after_intent(state: AgentState) -> str:
    """After intent_node, decide which node runs next."""
    
    # If we're already mid-collection, skip intent routing
    if state["collection_step"] != "idle":
        return route_collection_step(state)
    
    if state["intent"] == "inquiry":
        return "rag_node"
    else:
        # greeting or high_intent both go to responder first
        return "responder_node"


def route_after_responder(state: AgentState) -> str:
    """After responder_node, decide if we start collecting."""
    if state["collection_step"] == "name":
        return "collect_name_node"
    return END


def route_collection_step(state: AgentState) -> str:
    """Route to the correct collection node based on current step."""
    step_map = {
        "name":     "collect_name_node",
        "email":    "collect_email_node",
        "platform": "collect_platform_node",
        "done":     "lead_capture_node",
    }
    return step_map.get(state["collection_step"], END)


def route_after_collection(state: AgentState) -> str:
    """After any collection node, decide if we continue or end."""
    if state["collection_step"] == "done":
        return "lead_capture_node"
    if state["lead_captured"]:
        return END
    return END  # Stay put; graph re-runs on next user message
```

### Graph Assembly — `app/agent.py`

```python
from langgraph.graph import StateGraph, END
from app.state import AgentState
from app.nodes import (intent_node, rag_node, responder_node,
                       collect_name_node, collect_email_node,
                       collect_platform_node, lead_capture_node)
from app.edges import (route_after_intent, route_after_responder,
                       route_after_collection)

def build_graph():
    graph = StateGraph(AgentState)

    # Register all nodes
    graph.add_node("intent_node",        intent_node)
    graph.add_node("rag_node",           rag_node)
    graph.add_node("responder_node",     responder_node)
    graph.add_node("collect_name_node",  collect_name_node)
    graph.add_node("collect_email_node", collect_email_node)
    graph.add_node("collect_platform_node", collect_platform_node)
    graph.add_node("lead_capture_node",  lead_capture_node)

    # Entry point
    graph.set_entry_point("intent_node")

    # Edges
    graph.add_conditional_edges("intent_node", route_after_intent, {
        "rag_node":            "rag_node",
        "responder_node":      "responder_node",
        "collect_name_node":   "collect_name_node",
        "collect_email_node":  "collect_email_node",
        "collect_platform_node": "collect_platform_node",
        "lead_capture_node":   "lead_capture_node",
    })

    graph.add_edge("rag_node", "responder_node")

    graph.add_conditional_edges("responder_node", route_after_responder, {
        "collect_name_node": "collect_name_node",
        END: END,
    })

    graph.add_conditional_edges("collect_name_node", route_after_collection, {
        "collect_email_node": END,  # Graph ends; resumes on next user input
        END: END,
    })

    graph.add_conditional_edges("collect_email_node", route_after_collection, {
        "collect_platform_node": END,
        END: END,
    })

    graph.add_conditional_edges("collect_platform_node", route_after_collection, {
        "lead_capture_node": "lead_capture_node",
        END: END,
    })

    graph.add_edge("lead_capture_node", END)

    return graph.compile()


# Singleton — imported by Streamlit
agent = build_graph()
```

---

## 6. RAG Pipeline (ChromaDB)

### File: `app/rag.py`

#### Step 1 — Load & Chunk the Markdown

```python
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import MarkdownHeaderTextSplitter

def load_and_chunk_kb(kb_path: str):
    headers_to_split_on = [
        ("#",  "section_h1"),
        ("##", "section_h2"),
        ("###","section_h3"),
    ]
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )
    with open(kb_path, "r") as f:
        md_content = f.read()
    
    chunks = splitter.split_text(md_content)
    return chunks
```

Each chunk will have metadata like:
```json
{"section_h2": "Pro Plan", "section_h1": "Product Plans"}
```

This metadata is stored in ChromaDB and can be used for **metadata filtering** later (e.g., only search in "Pricing" sections when the query is about price).

#### Step 2 — Embed & Store in ChromaDB

```python
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from app.config import CHROMA_DB_PATH, OPENAI_API_KEY

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",  # Cheapest + fast, good enough for small KB
    api_key=OPENAI_API_KEY
)

def get_or_create_vectorstore(chunks=None):
    """
    If ChromaDB already has data (i.e., was previously ingested), 
    load it. Otherwise, ingest the chunks.
    """
    vectorstore = Chroma(
        collection_name="autostream_kb",
        embedding_function=embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    
    if chunks and vectorstore._collection.count() == 0:
        vectorstore.add_documents(chunks)
        print(f"Ingested {len(chunks)} chunks into ChromaDB.")
    
    return vectorstore
```

#### Step 3 — Retriever

```python
def build_retriever(vectorstore):
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}   # Top 3 most relevant chunks
    )
```

#### Step 4 — Query at Runtime

```python
def retrieve_context(query: str, retriever) -> str:
    docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in docs])
```

### Ingestion Script — `scripts/ingest_kb.py`

This is run **once** before starting the app:

```python
# python scripts/ingest_kb.py
from app.rag import load_and_chunk_kb, get_or_create_vectorstore

chunks = load_and_chunk_kb("knowledge_base/autostream_kb.md")
vectorstore = get_or_create_vectorstore(chunks)
print("Knowledge base ingested successfully.")
```

The `streamlit_app.py` also calls `get_or_create_vectorstore()` at startup — so if ChromaDB already exists, it just loads it. If it doesn't (fresh clone), it ingests automatically.

---

## 7. Intent Classification System

### File: `app/prompts.py` (intent section)

The classifier uses a **strict, few-shot prompt** to force GPT-4o-mini to return exactly one label.

```
INTENT_CLASSIFICATION_PROMPT = """
You are an intent classifier for AutoStream, a video editing SaaS.

Given the latest user message and recent conversation context, classify the user's intent.

INTENT DEFINITIONS:
- greeting     : User is saying hello, asking how you are, or making small talk.
- inquiry      : User is asking about product features, pricing, plans, or policies.
- high_intent  : User explicitly wants to sign up, try a plan, purchase, or start using AutoStream.

EXAMPLES:
User: "Hi there!"                                              → greeting
User: "What's the difference between Basic and Pro?"          → inquiry
User: "How much does the Pro plan cost?"                      → inquiry
User: "Do you offer refunds?"                                 → inquiry
User: "I want to try the Pro plan for my YouTube channel."    → high_intent
User: "Sign me up!"                                           → high_intent
User: "That sounds great, let's get started."                 → high_intent
User: "I'd like to upgrade to Pro."                           → high_intent

CONVERSATION HISTORY (last 3 turns):
{conversation_history}

LATEST USER MESSAGE:
{user_message}

Respond with ONLY one word: greeting, inquiry, or high_intent.
"""
```

### Why a Separate LLM Call for Intent?

Combining intent detection with the main response generation risks the LLM producing a creative response and "forgetting" to properly classify. By separating them:

- The classification call is deterministic and cheap (very short output).
- The response call can focus purely on being helpful and natural.
- We can add logging and unit tests specifically for intent accuracy.

---

## 8. Lead Collection Flow (Strict 3-Step)

### How It Works

The `collection_step` field in state acts as an **explicit cursor**. The LangGraph graph routes to different nodes based purely on this value — the LLM cannot influence the routing.

```
collection_step = "idle"    → Normal conversation
collection_step = "name"    → collect_name_node runs next turn
collection_step = "email"   → collect_email_node runs next turn
collection_step = "platform"→ collect_platform_node runs next turn
collection_step = "done"    → lead_capture_node fires immediately
```

### Turn-by-Turn Breakdown

**Turn 1 (High Intent Detected):**
- `intent_node` → `"high_intent"`
- `responder_node` sets `collection_step = "name"` and generates:
  > "That's awesome! I'd love to get you set up. To start, could you share your full name?"

**Turn 2 (User Provides Name):**
- `intent_node` fires but `collection_step != "idle"` → routes to `collect_name_node`
- `collect_name_node` extracts name, sets `collection_step = "email"`, generates:
  > "Great, thanks [Name]! What's the best email address to reach you at?"

**Turn 3 (User Provides Email):**
- Routes to `collect_email_node`
- Validates email with regex: `r'^[\w\.-]+@[\w\.-]+\.\w{2,}$'`
- If invalid → re-asks
- If valid → `collection_step = "platform"`, generates:
  > "Perfect! And which platform are you primarily creating content for? (e.g., YouTube, Instagram, TikTok)"

**Turn 4 (User Provides Platform):**
- Routes to `collect_platform_node`
- Extracts from known list
- Sets `collection_step = "done"` → graph immediately routes to `lead_capture_node`
- `lead_capture_node` calls `mock_lead_capture()` and generates:
  > "You're all set, [Name]! Our team will reach out to your email shortly to help you get started on AutoStream Pro. Welcome aboard! 🎉"

### Guard: Premature Tool Triggering Prevention

The `mock_lead_capture()` function is called **only inside `lead_capture_node`**, which is **only reached when `collection_step == "done"`**. `collection_step` advances only after successful field extraction. There is no way for the LLM to short-circuit this via its response text — the routing is purely code-controlled, not prompt-controlled.

---

## 9. Prompt Engineering Strategy

### All prompts live in `app/prompts.py`. No prompt strings anywhere else.

### System Prompt (Responder Node)

The base system prompt is always injected. It establishes the persona:

```
BASE_SYSTEM_PROMPT = """
You are Aria, the friendly and knowledgeable AI assistant for AutoStream — 
a SaaS platform offering automated video editing tools for content creators.

Your personality:
- Warm, professional, and enthusiastic about helping creators
- Concise — never give long walls of text
- Factually accurate — only mention features that exist in AutoStream

Your rules:
- Do NOT make up pricing, features, or policies.
- Do NOT ask for personal information until the user shows clear intent to sign up.
- If the user asks something you don't know, say so honestly.
- Keep responses under 4 sentences unless answering a detailed feature question.
"""
```

### Context Injection for RAG Turns

When `intent == "inquiry"`, the retrieved ChromaDB context is appended:

```
RAG_CONTEXT_INJECTION = """
---
RELEVANT KNOWLEDGE BASE CONTEXT (use this to answer the user's question accurately):
{rag_context}
---
Answer the user's question based ONLY on the above context. 
If the context doesn't contain the answer, say you'll check and get back to them.
"""
```

### Lead Collection Prompts

Each collection step has its own focused prompt — no ambiguity:

```python
ASK_NAME_PROMPT = """
The user has expressed interest in signing up for AutoStream Pro.
Ask them warmly for their full name to get started. 
Keep it to 1–2 sentences. Be friendly and enthusiastic.
"""

ASK_EMAIL_PROMPT = """
You just got the user's name: {name}.
Acknowledge their name naturally and ask for their email address.
Keep it to 1–2 sentences.
"""

ASK_PLATFORM_PROMPT = """
You have the user's name ({name}) and email.
Ask which content platform they primarily create for.
Give examples: YouTube, Instagram, TikTok, Twitch, etc.
Keep it to 1–2 sentences.
"""

LEAD_CAPTURED_PROMPT = """
Lead captured successfully for:
- Name: {name}
- Platform: {platform}

Generate a warm, 2–3 sentence confirmation message welcoming them to AutoStream Pro.
Mention that the team will reach out soon. Do NOT ask any more questions.
"""
```

---

## 10. Streamlit UI Design

### File: `ui/streamlit_app.py`

#### Session State Initialization

```python
import streamlit as st
from app.agent import agent
from app.state import AgentState
from langchain_core.messages import HumanMessage, AIMessage

def init_session():
    if "agent_state" not in st.session_state:
        st.session_state.agent_state = AgentState(
            messages=[],
            intent="unknown",
            rag_context="",
            lead_info={},
            collection_step="idle",
            lead_captured=False,
            turn_count=0
        )
    if "chat_display" not in st.session_state:
        st.session_state.chat_display = []  # List of (role, content) tuples
```

#### Main Chat Loop

```python
def main():
    st.set_page_config(page_title="AutoStream AI", page_icon="🎬", layout="centered")
    st.title("🎬 AutoStream Assistant")
    st.caption("Powered by AutoStream AI — your video editing companion")

    init_session()
    
    # Render chat history
    for role, content in st.session_state.chat_display:
        with st.chat_message(role):
            st.markdown(content)
    
    # Show status badge during lead collection
    step = st.session_state.agent_state["collection_step"]
    if step not in ("idle", "done"):
        progress_map = {"name": 1, "email": 2, "platform": 3}
        st.progress(progress_map[step] / 3, text=f"Setting you up... Step {progress_map[step]}/3")
    
    if st.session_state.agent_state["lead_captured"]:
        st.success("✅ You're all set! Check your inbox soon.")
    
    # Input box
    user_input = st.chat_input("Ask me about AutoStream...")
    
    if user_input:
        # Display user message
        st.session_state.chat_display.append(("user", user_input))
        
        # Add to state
        current_state = st.session_state.agent_state
        current_state["messages"].append(HumanMessage(content=user_input))
        
        # Run graph
        with st.spinner("Thinking..."):
            result_state = agent.invoke(current_state)
        
        # Extract the last AI message from result state
        ai_messages = [m for m in result_state["messages"] if isinstance(m, AIMessage)]
        last_reply = ai_messages[-1].content if ai_messages else "..."
        
        # Update state and display
        st.session_state.agent_state = result_state
        st.session_state.chat_display.append(("assistant", last_reply))
        
        st.rerun()
```

#### UI Features

- **Progress bar** during lead collection (Step 1/3, 2/3, 3/3)
- **Success banner** after lead is captured
- **Spinner** while the graph runs
- **Intent badge** (optional debug mode — can show `st.sidebar` with current intent, collection step, lead_info for demo purposes)
- **Reset button** in sidebar to clear session and start over

#### Sidebar Debug Panel (Demo Mode)

```python
with st.sidebar:
    st.header("🔍 Agent State (Debug)")
    state = st.session_state.agent_state
    st.json({
        "intent":          state["intent"],
        "collection_step": state["collection_step"],
        "lead_info":       state["lead_info"],
        "lead_captured":   state["lead_captured"],
        "turn_count":      state["turn_count"],
    })
    if st.button("🔄 Reset Conversation"):
        del st.session_state["agent_state"]
        del st.session_state["chat_display"]
        st.rerun()
```

This sidebar is **extremely useful for the demo video** — reviewers can see the state machine updating in real time.

---

## 11. Mock Tool — Lead Capture

### File: `app/tools.py`

```python
import json
from datetime import datetime

# In-memory log of all captured leads (persists for session)
_captured_leads = []

def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Mock API function for lead capture.
    In production, this would POST to a CRM like HubSpot or Salesforce.
    """
    lead = {
        "name":      name,
        "email":     email,
        "platform":  platform,
        "captured_at": datetime.utcnow().isoformat(),
        "status":    "qualified"
    }
    
    _captured_leads.append(lead)
    
    # Console log (as required by assignment)
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    
    # Simulate CRM response
    return {
        "success": True,
        "lead_id": f"LEAD-{len(_captured_leads):04d}",
        "message": f"Lead for {name} captured successfully."
    }


def get_all_leads() -> list:
    """Helper to view all captured leads (for testing/demo)."""
    return _captured_leads
```

The mock function follows the required signature from the assignment and additionally:
- Returns a structured response (simulating a real CRM API)
- Logs to console as required
- Stores leads in memory for session visibility

---

## 12. Config & Environment

### File: `app/config.py`

```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY")
CHROMA_DB_PATH  = os.getenv("CHROMA_DB_PATH", "./chroma_db")
KB_PATH         = os.getenv("KB_PATH", "./knowledge_base/autostream_kb.md")
LLM_MODEL       = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
DEBUG_MODE      = os.getenv("DEBUG_MODE", "false").lower() == "true"

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set. Please add it to your .env file.")
```

### File: `.env.example`

```
OPENAI_API_KEY=sk-...
CHROMA_DB_PATH=./chroma_db
KB_PATH=./knowledge_base/autostream_kb.md
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
DEBUG_MODE=false
```

---

## 13. requirements.txt

```
# Core LLM + Agent
langchain==0.3.x
langgraph==0.2.x
langchain-openai==0.2.x
langchain-chroma==0.1.x
langchain-community==0.3.x
openai==1.x

# Vector DB
chromadb==0.5.x

# UI
streamlit==1.35.x

# Utilities
python-dotenv==1.0.x
pydantic==2.x

# Testing
pytest==8.x
pytest-asyncio==0.23.x
```

> **Note for implementation:** Pin exact versions (e.g., `langchain==0.3.14`) using `pip freeze > requirements.txt` after setting up the working environment, to ensure reproducibility.

---

## 14. README.md Content Plan

### Structure

```markdown
# AutoStream AI Agent

> A LangGraph-powered conversational AI that converts social media 
> conversations into qualified leads for AutoStream.

## Quick Start

### Prerequisites
- Python 3.9+
- OpenAI API key

### Setup
\`\`\`bash
git clone <repo>
cd autostream-agent
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
\`\`\`

### Ingest Knowledge Base (First Time Only)
\`\`\`bash
python scripts/ingest_kb.py
\`\`\`

### Run the App
\`\`\`bash
streamlit run ui/streamlit_app.py
\`\`\`

## Architecture (~200 words)

**Why LangGraph?**
[Explain: explicit state machine, deterministic routing, 
easy to extend, stateful across turns]

**State Management:**
[Explain: AgentState TypedDict, persisted in Streamlit session_state,
collection_step cursor, messages list as memory buffer]

**RAG Pipeline:**
[Explain: Markdown KB → MarkdownHeaderTextSplitter → 
text-embedding-3-small → ChromaDB → similarity_search(k=3)]

**Intent Classification:**
[Explain: separate LLM call, few-shot prompt, returns single label,
drives conditional edge routing]

## WhatsApp Deployment
[See Section 15 below]

## Running Tests
\`\`\`bash
pytest tests/ -v
\`\`\`
```

---

## 15. WhatsApp Webhook Architecture

### Overview

To deploy this agent on WhatsApp, we use the **WhatsApp Business API (Cloud API)** provided by Meta. The architecture bridges the LangGraph agent with WhatsApp's webhook system.

### Architecture Diagram

```
WhatsApp User
     │  (sends message)
     ▼
Meta WhatsApp Cloud API
     │  (POST webhook event)
     ▼
┌──────────────────────────────────────┐
│         FastAPI Webhook Server       │
│                                      │
│  POST /webhook                       │
│   1. Verify signature (HMAC-SHA256)  │
│   2. Parse sender phone + message    │
│   3. Load session from Redis         │
│   4. Run LangGraph agent             │
│   5. Save updated session to Redis   │
│   6. Call WhatsApp API → send reply  │
└──────────────────────────────────────┘
     │
     ▼
Redis (Session Store)
  key: "session:{phone_number}"
  value: serialized AgentState JSON
```

### Step-by-Step Integration Plan

**Step 1 — Meta App Setup**
- Create a Meta Developer App at developers.facebook.com
- Add "WhatsApp" product → get a test phone number
- Subscribe to the `messages` webhook event

**Step 2 — FastAPI Webhook Server (`webhook_server.py`)**

```python
from fastapi import FastAPI, Request, HTTPException
import hmac, hashlib, json
import redis
from app.agent import agent
from app.state import AgentState

app = FastAPI()
r = redis.Redis(host='localhost', port=6379, decode_responses=True)

VERIFY_TOKEN  = "your_meta_verify_token"
APP_SECRET    = "your_meta_app_secret"
WA_API_TOKEN  = "your_whatsapp_bearer_token"
WA_PHONE_ID   = "your_phone_number_id"

@app.get("/webhook")
async def verify_webhook(request: Request):
    """Meta webhook verification handshake."""
    params = dict(request.query_params)
    if params.get("hub.verify_token") == VERIFY_TOKEN:
        return int(params["hub.challenge"])
    raise HTTPException(status_code=403)

@app.post("/webhook")
async def receive_message(request: Request):
    """Handle incoming WhatsApp messages."""
    # 1. Verify HMAC signature
    body = await request.body()
    sig = request.headers.get("X-Hub-Signature-256", "").replace("sha256=", "")
    expected = hmac.new(APP_SECRET.encode(), body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise HTTPException(status_code=403, detail="Invalid signature")
    
    # 2. Parse message
    data = json.loads(body)
    entry = data["entry"][0]["changes"][0]["value"]
    if "messages" not in entry:
        return {"status": "no message"}
    
    message = entry["messages"][0]
    sender_phone = message["from"]
    user_text    = message["text"]["body"]
    
    # 3. Load or create session from Redis
    session_key = f"session:{sender_phone}"
    raw_session = r.get(session_key)
    
    if raw_session:
        state = AgentState(**json.loads(raw_session))
        # Deserialize messages from JSON dicts back to LangChain message objects
        state["messages"] = deserialize_messages(state["messages"])
    else:
        state = default_agent_state()  # Fresh state
    
    # 4. Run LangGraph agent
    state["messages"].append(HumanMessage(content=user_text))
    result_state = agent.invoke(state)
    
    # 5. Save updated state to Redis (TTL: 24 hours)
    serializable = {**result_state, "messages": serialize_messages(result_state["messages"])}
    r.setex(session_key, 86400, json.dumps(serializable))
    
    # 6. Extract reply and send back via WhatsApp API
    ai_messages = [m for m in result_state["messages"] if isinstance(m, AIMessage)]
    reply_text  = ai_messages[-1].content if ai_messages else "Sorry, I didn't catch that."
    
    send_whatsapp_message(sender_phone, reply_text)
    
    return {"status": "ok"}
```

**Step 3 — Session Persistence with Redis**

WhatsApp conversations are stateless from Meta's side — each webhook POST is independent. We use **Redis** to store the `AgentState` JSON per phone number with a 24-hour TTL. On each incoming message:
1. Load the previous state from Redis
2. Append new user message
3. Run the graph
4. Save updated state back to Redis

**Step 4 — Deployment**
- Deploy the FastAPI server to a public HTTPS endpoint (e.g., Railway, Render, or AWS EC2 + Nginx)
- Register the URL in the Meta Developer Console as the webhook callback URL
- Set the verify token in both Meta Console and your `.env`

**Step 5 — WhatsApp Message Sender Helper**

```python
import httpx

def send_whatsapp_message(to: str, text: str):
    url = f"https://graph.facebook.com/v19.0/{WA_PHONE_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WA_API_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "text",
        "text": {"body": text}
    }
    httpx.post(url, headers=headers, json=payload)
```

---

## 16. Testing Strategy

### File: `tests/test_intent.py`

```python
# Unit tests for intent classifier accuracy
test_cases = [
    ("Hi there!",                                   "greeting"),
    ("What's the price of the Pro plan?",           "inquiry"),
    ("Do you offer refunds?",                       "inquiry"),
    ("I want to sign up for the Pro plan!",         "high_intent"),
    ("Let's get started, I'm ready.",               "high_intent"),
    ("What resolution does the Basic plan support?","inquiry"),
]

def test_intent_classification():
    for message, expected_intent in test_cases:
        result = classify_intent(message)
        assert result == expected_intent, f"FAIL: '{message}' → got '{result}', expected '{expected_intent}'"
```

### File: `tests/test_rag.py`

```python
# Tests that retrieval returns relevant chunks
def test_pricing_query():
    context = retrieve_context("How much does Pro plan cost?", retriever)
    assert "$79" in context

def test_refund_query():
    context = retrieve_context("What is the refund policy?", retriever)
    assert "7 days" in context

def test_resolution_query():
    context = retrieve_context("What resolution does Basic support?", retriever)
    assert "720p" in context
```

### File: `tests/test_lead_flow.py`

```python
# Integration test: full 4-turn lead capture flow
def test_full_lead_capture_flow():
    state = default_agent_state()
    
    # Turn 1: high intent
    state["messages"].append(HumanMessage("I want to try Pro for my YouTube channel"))
    state = agent.invoke(state)
    assert state["collection_step"] == "name"
    
    # Turn 2: provide name
    state["messages"].append(HumanMessage("My name is Alex Johnson"))
    state = agent.invoke(state)
    assert state["lead_info"]["name"] == "Alex Johnson"
    assert state["collection_step"] == "email"
    
    # Turn 3: provide email
    state["messages"].append(HumanMessage("alex@example.com"))
    state = agent.invoke(state)
    assert state["lead_info"]["email"] == "alex@example.com"
    assert state["collection_step"] == "platform"
    
    # Turn 4: provide platform
    state["messages"].append(HumanMessage("YouTube"))
    state = agent.invoke(state)
    assert state["lead_info"]["platform"] == "YouTube"
    assert state["lead_captured"] == True
```

---

## 17. Implementation Order (Step-by-Step)

Follow this sequence to avoid dependency issues:

| Step | Task | File(s) |
|---|---|---|
| 1 | Set up virtual env, install deps | `requirements.txt` |
| 2 | Create `.env` from `.env.example` | `.env` |
| 3 | Write `AgentState` schema | `app/state.py` |
| 4 | Write config loader | `app/config.py` |
| 5 | Write knowledge base markdown | `knowledge_base/autostream_kb.md` |
| 6 | Write RAG pipeline (load, embed, store, retrieve) | `app/rag.py` |
| 7 | Run ingestion script, verify ChromaDB has data | `scripts/ingest_kb.py` |
| 8 | Write all prompts (centralized) | `app/prompts.py` |
| 9 | Write `mock_lead_capture()` | `app/tools.py` |
| 10 | Write all node functions | `app/nodes.py` |
| 11 | Write all conditional edge functions | `app/edges.py` |
| 12 | Assemble and compile the LangGraph | `app/agent.py` |
| 13 | Test graph in a Python REPL / CLI loop | (ad hoc) |
| 14 | Build Streamlit UI | `ui/streamlit_app.py` |
| 15 | Write unit + integration tests | `tests/` |
| 16 | Write README.md | `README.md` |
| 17 | Record demo video | — |

---

*End of Implementation Plan — AutoStream AI Agent*  
*Stack: GPT-4o-mini · LangGraph · ChromaDB · Streamlit*