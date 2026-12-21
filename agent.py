import os
import sqlite3
from typing import Annotated, Literal
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AnyMessage,
    SystemMessage,
    ToolMessage,
    AIMessage,
    RemoveMessage,
)
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt

from tools import ALL_TOOLS, TOOLS_BY_NAME, SENSITIVE_TOOLS

load_dotenv()

MAX_TOOL_RETRIES = 3
MAX_TOOL_OUTPUT_CHARS = 2000
MAX_HISTORY_MESSAGES = 6
MEMORY_DB_PATH = "agent_memory.db"

SYSTEM_MESSAGE = """You are a Smart Career Research & Task Agent.
Your job is to help the user research job market trends, understand technical and career concepts, analyze skill gaps, plan deadlines, and manage career notes.

Rules:
1. For latest career news, hiring trends, salary updates, or job market insights, ALWAYS use `tavily_search` and include clickable source links.
2. For background explanations and core concepts (e.g., RAG, LLMs, Software Engineering, Data Science), ALWAYS use `wikipedia_search`.
3. For any arithmetic or multi-step calculations (including days left calculations, salary breakdowns, or study schedules), ALWAYS use `calculator` — never calculate mentally.
4. For current date, time, day of week, or timezone questions, ALWAYS use `get_datetime`.
5. For comparing a candidate's skills against a job description, use `resume_job_matcher`.
6. For notes, use `save_note`, `list_notes`, `search_notes`, and `delete_note`. Saving and deleting notes require explicit user approval. If the user rejects an action, politely acknowledge it and do not retry unless asked again.
7. If a tool returns an ERROR, inspect the message and retry with corrected inputs (up to the retry limit) or clearly explain the failure.
8. Chain multiple tools in sequence when a request has several parts.
9. Respond clearly with structured bullet points and actionable next steps.
"""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str
    tool_retries: int
    last_error: str


def _get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in environment.")
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.2,
        streaming=True,
    ).bind_tools(ALL_TOOLS)


def _sanitize_history(messages: list[AnyMessage], max_count: int = MAX_HISTORY_MESSAGES) -> list[AnyMessage]:
    """Keep recent messages without leaving orphan ToolMessages that crash Groq's Harmony tokenizer."""
    recent = messages[-max_count:]

    # Agar slice ke shuru mein ToolMessage aa jaye to usay drop karein
    while recent and isinstance(recent[0], ToolMessage):
        recent = recent[1:]

    # Agar kisi AIMessage mein tool_calls hain to uske saath ke ToolMessages valid aur named hon
    valid_tool_ids = set()
    cleaned: list[AnyMessage] = []
    for msg in recent:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if tc.get("id"):
                    valid_tool_ids.add(tc["id"])
            cleaned.append(msg)
        elif isinstance(msg, ToolMessage):
            if msg.tool_call_id in valid_tool_ids and getattr(msg, "name", None):
                cleaned.append(msg)
            # warna orphan ToolMessage ko skip karein
        else:
            cleaned.append(msg)

    return cleaned


def agent_node(state: AgentState) -> dict:
    """Call the LLM with the system prompt, optional conversation summary, and safe recent history."""
    llm = _get_llm()
    sys_content = SYSTEM_MESSAGE
    if state.get("summary"):
        sys_content += f"\n\nConversation Summary (older turns):\n{state['summary']}"

    safe_messages = _sanitize_history(state["messages"], MAX_HISTORY_MESSAGES)
    messages = [SystemMessage(content=sys_content)] + safe_messages
    response = llm.invoke(messages)
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "summarize", "end"]:
    """Route based on tool calls, retry limits, or conversation length."""
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", None) or []

    if tool_calls:
        if state.get("tool_retries", 0) >= MAX_TOOL_RETRIES:
            return "end"
        return "tools"

    if len(state["messages"]) > 10:
        return "summarize"

    return "end"


def tools_node(state: AgentState) -> dict:
    """Execute tool calls with human approval for sensitive note actions and error handling."""
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", [])
    results: list[ToolMessage] = []
    retries = state.get("tool_retries", 0)
    last_error = ""

    for call in tool_calls:
        name = call["name"]
        args = call["args"]
        call_id = call["id"]

        if name in SENSITIVE_TOOLS:
            decision = interrupt(
                {
                    "action": name,
                    "args": args,
                    "question": f"Approve executing `{name}` with arguments: {args}?",
                }
            )
            approved = False
            if isinstance(decision, bool):
                approved = decision
            elif isinstance(decision, str):
                approved = decision.strip().lower() in {
                    "y",
                    "yes",
                    "approve",
                    "approved",
                    "true",
                }

            if not approved:
                results.append(
                    ToolMessage(
                        content=f"CANCELLED BY USER: `{name}` was not approved.",
                        tool_call_id=call_id,
                        name=name,
                    )
                )
                continue

        tool_fn = TOOLS_BY_NAME.get(name)
        if not tool_fn:
            retries += 1
            last_error = f"Unknown tool: {name}"
            results.append(
                ToolMessage(
                    content=f"ERROR: Tool '{name}' does not exist.",
                    tool_call_id=call_id,
                    name=name,
                )
            )
            continue

        try:
            output = tool_fn.invoke(args)
            output_str = str(output)

            if len(output_str) > MAX_TOOL_OUTPUT_CHARS:
                output_str = (
                    output_str[:MAX_TOOL_OUTPUT_CHARS]
                    + "\n...[truncated to stay within token limit]"
                )

            if output_str.startswith("ERROR:"):
                retries += 1
                last_error = output_str
            else:
                retries = 0
                last_error = ""
            results.append(
                ToolMessage(
                    content=output_str,
                    tool_call_id=call_id,
                    name=name,
                )
            )
        except Exception as exc:
            retries += 1
            last_error = f"Tool `{name}` failed: {exc}"
            results.append(
                ToolMessage(
                    content=f"ERROR: {last_error} (Attempt {retries}/{MAX_TOOL_RETRIES})",
                    tool_call_id=call_id,
                    name=name,
                )
            )

    return {
        "messages": results,
        "tool_retries": retries,
        "last_error": last_error,
    }


def summarize_node(state: AgentState) -> dict:
    """Compress older messages into a plain-text running summary (no tool schemas sent)."""
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.1)
    existing_summary = state.get("summary", "")

    transcript = "\n".join(
        f"{m.type.upper()}: {str(m.content)[:400]}"
        for m in state["messages"][-8:]
        if getattr(m, "content", None)
    )

    prompt = (
        f"Existing summary:\n{existing_summary}\n\n"
        f"Recent conversation:\n{transcript}\n\n"
        "Update the summary by incorporating the key facts, tool results, and user career goals. Keep it concise."
    )
    response = llm.invoke([SystemMessage(content=prompt)])
    to_remove = [RemoveMessage(id=m.id) for m in state["messages"][:-4] if m.id]
    return {"summary": response.content, "messages": to_remove}


def build_graph(db_path: str = MEMORY_DB_PATH):
    """Compile the StateGraph with a persistent SqliteSaver checkpointer."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "summarize": "summarize",
            "end": END,
        },
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("summarize", END)

    return builder.compile(checkpointer=checkpointer)
