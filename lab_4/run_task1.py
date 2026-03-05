from react_agent_task1 import build_agent


def main():
    agent = build_agent()

    print("=== ReAct Agent (GigaChat + LangGraph) ===")
    print("Напишите свой вопрос. Для выхода наберите: exit или quit.\n")

    while True:
        user_text = input(">>> ").strip()
        if user_text.lower() in ("exit", "quit"):
            break
        if not user_text:
            continue

        result = agent.invoke(
            {"messages": [("user", user_text)]}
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
