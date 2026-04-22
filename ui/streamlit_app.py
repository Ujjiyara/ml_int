import sys
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import agent
from app.config import settings
from app.state import default_agent_state


def init_session() -> None:
    if "agent_state" not in st.session_state:
        st.session_state.agent_state = default_agent_state()
    if "chat_display" not in st.session_state:
        st.session_state.chat_display = []


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Agent Debug")
        state = st.session_state.agent_state
        st.json(
            {
                "intent": state["intent"],
                "collection_step": state["collection_step"],
                "lead_info": state["lead_info"],
                "lead_captured": state["lead_captured"],
                "turn_count": state["turn_count"],
                "debug_mode": settings.debug_mode,
            }
        )

        if st.button("Reset Conversation"):
            st.session_state.pop("agent_state", None)
            st.session_state.pop("chat_display", None)
            st.rerun()


def render_progress() -> None:
    step = st.session_state.agent_state["collection_step"]
    if step in ("name", "email", "platform"):
        progress_map = {"name": 1, "email": 2, "platform": 3}
        current = progress_map[step]
        st.progress(current / 3, text=f"Setting you up... Step {current}/3")

    if st.session_state.agent_state["lead_captured"]:
        st.success("You are all set. Check your inbox soon.")


def main() -> None:
    st.set_page_config(page_title="AutoStream AI", page_icon="🎬", layout="centered")
    st.title("🎬 AutoStream Assistant")
    st.caption("LangGraph + ChromaDB + GPT-4o-mini")

    init_session()
    render_sidebar()

    for role, content in st.session_state.chat_display:
        with st.chat_message(role):
            st.markdown(content)

    render_progress()

    user_input = st.chat_input("Ask me about AutoStream...")
    if not user_input:
        return

    st.session_state.chat_display.append(("user", user_input))
    current_state = st.session_state.agent_state
    current_state["messages"].append(HumanMessage(content=user_input))

    with st.spinner("Thinking..."):
        result_state = agent.invoke(current_state)

    ai_messages = [m for m in result_state["messages"] if isinstance(m, AIMessage)]
    last_reply = ai_messages[-1].content if ai_messages else "I can help with pricing, plans, and setup."

    st.session_state.agent_state = result_state
    st.session_state.chat_display.append(("assistant", last_reply))
    st.rerun()


if __name__ == "__main__":
    main()
