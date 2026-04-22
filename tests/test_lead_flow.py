from langchain_core.messages import HumanMessage

from app.agent import agent
from app.state import default_agent_state
from app.tools import get_all_leads, reset_captured_leads


def test_full_lead_capture_flow():
    reset_captured_leads()
    state = default_agent_state()

    state["messages"].append(HumanMessage(content="I want to try Pro for my YouTube channel"))
    state = agent.invoke(state)
    assert state["collection_step"] == "name"

    state["messages"].append(HumanMessage(content="My name is Alex Johnson"))
    state = agent.invoke(state)
    assert state["lead_info"]["name"] == "Alex Johnson"
    assert state["collection_step"] == "email"

    state["messages"].append(HumanMessage(content="alex@example.com"))
    state = agent.invoke(state)
    assert state["lead_info"]["email"] == "alex@example.com"
    assert state["collection_step"] == "platform"

    state["messages"].append(HumanMessage(content="YouTube"))
    state = agent.invoke(state)
    assert state["lead_info"]["platform"] == "YouTube"
    assert state["lead_captured"] is True

    leads = get_all_leads()
    assert len(leads) == 1
    assert leads[0]["name"] == "Alex Johnson"
