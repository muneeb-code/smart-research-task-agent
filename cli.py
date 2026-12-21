from langchain_core.messages import HumanMessage, AIMessageChunk
from langgraph.types import Command
from agent import build_graph


def stream_turn(graph, input_data, config):
    """Stream tokens and tool executions, returning True if paused on an interrupt."""
    interrupted = False
    for mode, chunk in graph.stream(
        input_data, config=config, stream_mode=["messages", "updates"]
    ):
        if mode == "messages":
            msg_chunk, metadata = chunk
            if isinstance(msg_chunk, AIMessageChunk) and msg_chunk.content:
                if metadata.get("langgraph_node") == "agent":
                    print(msg_chunk.content, end="", flush=True)
        elif mode == "updates":
            if "__interrupt__" in chunk:
                interrupted = True
                for intr in chunk["__interrupt__"]:
                    print(f"\n\n[APPROVAL REQUIRED] {intr.value['question']}")
            elif "agent" in chunk:
                last_msg = chunk["agent"]["messages"][-1]
                tool_calls = getattr(last_msg, "tool_calls", [])
                for tc in tool_calls:
                    print(f"\n[Running tool: {tc['name']} | args={tc['args']}]")
            elif "tools" in chunk:
                for tm in chunk["tools"]["messages"]:
                    print(f"[Tool finished: {tm.name}]")
    print()
    return interrupted


def main():
    graph = build_graph()
    thread_id = input("Enter thread ID (default: 'career-1'): ").strip() or "career-1"
    print(f"\nSmart Career Research & Task Agent started (thread: {thread_id})")
    print("Commands: /thread <new_id>  |  /quit\n")

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"/quit", "exit"}:
            break
        if user_input.startswith("/thread "):
            thread_id = user_input.split(" ", 1)[1].strip() or "career-1"
            print(f"Switched to thread: {thread_id}")
            continue

        config = {"configurable": {"thread_id": thread_id}}
        print("Assistant: ", end="", flush=True)

        paused = stream_turn(
            graph,
            {"messages": [HumanMessage(content=user_input)], "tool_retries": 0},
            config,
        )

        # Handle human approval loop if paused on save_note / delete_note
        while paused:
            ans = input("Approve? (yes/no): ").strip().lower()
            print("Assistant: ", end="", flush=True)
            paused = stream_turn(graph, Command(resume=ans), config)


if __name__ == "__main__":
    main()
