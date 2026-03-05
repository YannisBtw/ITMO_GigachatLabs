from react_agent_task4 import run_multiagent


def main():
    thread_id = "multiagent"
    max_iters = 3

    print("=== Multi-Agent System (Research + Critic) ===")
    print("Команды:")
    print("  /thread <id>  — сменить ветку памяти")
    print("  /iters <n>    — число итераций (по умолчанию 3)")
    print("  exit / quit   — выход\n")

    while True:
        user_text = input(f"[{thread_id}] >>> ").strip()

        if user_text.lower() in ("exit", "quit"):
            break

        if user_text.startswith("/thread "):
            thread_id = user_text.replace("/thread ", "", 1).strip() or thread_id
            print(f"(thread_id={thread_id})\n")
            continue

        if user_text.startswith("/iters "):
            raw = user_text.replace("/iters ", "", 1).strip()
            if raw.isdigit() and int(raw) > 0:
                max_iters = int(raw)
                print(f"(max_iters={max_iters})\n")
            else:
                print("(нужно число > 0)\n")
            continue

        if not user_text:
            continue

        final_answer = run_multiagent(
            question=user_text,
            thread_id=thread_id,
            max_iters=max_iters,
        )

        print("\n=== Финальный ответ ===\n")
        print(final_answer)
        print()


if __name__ == "__main__":
    main()
