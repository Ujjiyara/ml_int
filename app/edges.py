from langgraph.graph import END

from app.state import AgentState


def route_collection_step(state: AgentState) -> str:
    step_map = {
        "name": "collect_name_node",
        "email": "collect_email_node",
        "platform": "collect_platform_node",
        "done": "lead_capture_node",
    }
    return step_map.get(state["collection_step"], END)


def route_after_intent(state: AgentState) -> str:
    # During active collection, routing is controlled strictly by collection_step.
    if state["collection_step"] != "idle" and not state["lead_captured"]:
        return route_collection_step(state)

    if state["intent"] == "inquiry":
        return "rag_node"

    return "responder_node"


def route_after_responder(state: AgentState):
    # End this turn after responder; next user turn continues collection if needed.
    return END


def route_after_collection(state: AgentState):
    if state["collection_step"] == "done" and not state["lead_captured"]:
        return "lead_capture_node"
    return END
