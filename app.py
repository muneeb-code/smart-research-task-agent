import streamlit as st
from langchain_core.messages import HumanMessage, AIMessageChunk
from langgraph.types import Command
from agent import build_graph

st.set_page_config(page_title="Smart Career Research & Task Agent", page_icon="💼", layout="wide")


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()

st.sidebar.title("Thread & Settings")
thread_id = st.sidebar.text_input("Conversation Thread ID", value="career-1")
st.sidebar.caption("Memory persists in SQLite (`agent_memory.db`). Notes persist in `notes.db`.")

if "chat_logs" not in st.session_state:
    st.session_state.chat_logs = {}
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None

logs = st.session_state.chat_logs.setdefault(thread_id, [])

st.title("Smart Career Research & Task Agent")
st.caption("Domain: Career | Built with LangGraph StateGraph")

for msg in logs:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


def run_and_render(payload):
    config = {"configurable": {"thread_id": thread_id}}
    with st.chat_message("assistant"):
        tool_box = st.status("Thinking...", expanded=True)
        placeholder = st.empty()
        full_text = ""
        interrupted_payload = None

        for mode, chunk in graph.stream(
            payload, config=config, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                msg_chunk, metadata = chunk
                if isinstance(msg_chunk, AIMessageChunk) and msg_chunk.content:
                    if metadata.get("langgraph_node") == "agent":
                        full_text += msg_chunk.content
                        placeholder.markdown(full_text + "▌")
            elif mode == "updates":
                if "__interrupt__" in chunk:
                    interrupted_payload = chunk["__interrupt__"][0].value
                    tool_box.update(label="Waiting for user approval", state="running")
                elif "agent" in chunk:
                    last_msg = chunk["agent"]["messages"][-1]
                    for tc in getattr(last_msg, "tool_calls", []):
                        tool_box.write(f"Running **{tc['name']}** with `{tc['args']}`")
                elif "tools" in chunk:
                    for tm in chunk["tools"]["messages"]:
                        tool_box.write(f"Completed **{tm.name}**")

        placeholder.markdown(full_text)
        if not interrupted_payload:
            tool_box.update(label="Done", state="complete", expanded=False)

    if full_text:
        logs.append({"role": "assistant", "content": full_text})
    st.session_state.pending_interrupt = interrupted_payload


# Render approval buttons if paused on save_note or delete_note
if st.session_state.pending_interrupt:
    intr = st.session_state.pending_interrupt
    st.warning(f"**Approval Required:** {intr['question']}")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Approve", type="primary"):
            st.session_state.pending_interrupt = None
            run_and_render(Command(resume="yes"))
            st.rerun()
    with col2:
        if st.button("Reject"):
            st.session_state.pending_interrupt = None
            run_and_render(Command(resume="no"))
            st.rerun()

if prompt := st.chat_input("Ask about job trends, concepts, skill gaps, deadlines, or notes..."):
    logs.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    run_and_render({"messages": [HumanMessage(content=prompt)], "tool_retries": 0})
    st.rerun()
