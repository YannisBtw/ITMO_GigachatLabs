from react_agent_task2 import build_agent_with_memory


def main():
    agent = build_agent_with_memory()

    print("=== ReAct Agent (GigaChat + LangGraph) c MemorySaver ===")
    thread_id = input(
        "Введите thread_id (например: user1): ").strip() or "user1"
    print("Напишите свой вопрос. Для смены thread_id: /thread <id>.\n")

    while True:
        user_text = input(f"[{thread_id}] >>> ").strip()

        if user_text.lower() in ("exit", "quit"):
            break

        if user_text.startswith("/thread "):
            thread_id = user_text.replace("/thread ", "",
                                          1).strip() or thread_id
            print(f"(переключились на thread_id={thread_id})\n")
            continue

        if not user_text:
            continue

        result = agent.invoke(
            {"messages": [("user", user_text)]},
            config={"configurable": {"thread_id": thread_id}},
        )

        messages = result.get("messages", [])
        if messages:
            last = messages[-1]
            content = getattr(last, "content", str(last))
            print("\n" + content + "\n")
        else:
            print("\n(нет ответа)\n")


if __name__ == "__main__":
    main()
