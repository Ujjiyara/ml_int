from typing import List, Literal, Optional, TypedDict, cast

from langchain_core.messages import BaseMessage


class LeadInfo(TypedDict, total=False):
    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]


class AgentState(TypedDict):
    messages: List[BaseMessage]
    intent: Literal["greeting", "inquiry", "high_intent", "unknown"]
    rag_context: str
    lead_info: LeadInfo
    collection_step: Literal["name", "email", "platform", "done", "idle"]
    lead_captured: bool
    turn_count: int


def default_agent_state() -> AgentState:
    return {
        "messages": [],
        "intent": "unknown",
        "rag_context": "",
        "lead_info": cast(LeadInfo, {}),
        "collection_step": "idle",
        "lead_captured": False,
        "turn_count": 0,
    }
