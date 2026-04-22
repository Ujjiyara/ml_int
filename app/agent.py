from langgraph.graph import END, StateGraph

from app.edges import route_after_collection, route_after_intent, route_after_responder
from app.nodes import (
    collect_email_node,
    collect_name_node,
    collect_platform_node,
    intent_node,
    lead_capture_node,
    rag_node,
    responder_node,
)
from app.state import AgentState


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("intent_node", intent_node)
    graph.add_node("rag_node", rag_node)
    graph.add_node("responder_node", responder_node)
    graph.add_node("collect_name_node", collect_name_node)
    graph.add_node("collect_email_node", collect_email_node)
    graph.add_node("collect_platform_node", collect_platform_node)
    graph.add_node("lead_capture_node", lead_capture_node)

    graph.set_entry_point("intent_node")

    graph.add_conditional_edges(
        "intent_node",
        route_after_intent,
        {
            "rag_node": "rag_node",
            "responder_node": "responder_node",
            "collect_name_node": "collect_name_node",
            "collect_email_node": "collect_email_node",
            "collect_platform_node": "collect_platform_node",
            "lead_capture_node": "lead_capture_node",
        },
    )

    graph.add_edge("rag_node", "responder_node")

    graph.add_conditional_edges(
        "responder_node",
        route_after_responder,
        {
            END: END,
        },
    )

    graph.add_conditional_edges(
        "collect_name_node",
        route_after_collection,
        {
            "lead_capture_node": "lead_capture_node",
            END: END,
        },
    )

    graph.add_conditional_edges(
        "collect_email_node",
        route_after_collection,
        {
            "lead_capture_node": "lead_capture_node",
            END: END,
        },
    )

    graph.add_conditional_edges(
        "collect_platform_node",
        route_after_collection,
        {
            "lead_capture_node": "lead_capture_node",
            END: END,
        },
    )

    graph.add_edge("lead_capture_node", END)

    return graph.compile()


agent = build_graph()
