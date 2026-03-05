import os
from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat

from react_agent_task3 import build_agent_with_rag

load_dotenv()

def build_critic_agent() -> object:
    """Собирает агента-критика."""
    return GigaChat(
        credentials=os.getenv('GIGACHAT_CREDENTIALS'),
        ca_bundle_file=os.getenv("GIGACHAT_CA_BUNDLE"),
        model=os.getenv('GIGACHAT_MODEL'),
        scope=os.getenv('GIGACHAT_SCOPE'),
        timeout=120
    )

CRITIC_PROMPT = """
Ты — CriticAgent. Твоя задача — оценить ответ ResearchAgent.

Критерии:
1) полнота и точность
2) структура (коротко, по пунктам — если уместно)
3) отсутствие выдуманных фактов
4) если нужны источники (новости/актуальные факты/цифры) — они должны быть

Формат ответа:
- Если всё хорошо: напиши строго "OK"
- Иначе: напиши строго
IMPROVE:
<список конкретных правок, что добавить/убрать/уточнить>
"""

def run_multiagent(
    question: str,
    thread_id: str = "multiagent",
    max_iters: int = 3,
) -> str:
    """
    Запускает итерационный цикл:
    ResearchAgent → CriticAgent → (доработка) → OK
    """
    research_agent = build_agent_with_rag()
    critic = build_critic_agent()

    feedback = ""
    answer = ""

    for step in range(1, max_iters + 1):
        print(f"\n=== Итерация {step}/{max_iters} ===")

        prompt = question
        if feedback:
            prompt += f"\n\nЗамечания CriticAgent (выполни строго):\n{feedback}"

        result = research_agent.invoke(
            {"messages": [("user", prompt)]},
            config={"configurable": {"thread_id": thread_id}},
        )

        messages = result.get("messages", [])
        answer = getattr(messages[-1], "content", "") if messages else ""
        print("\n[ResearchAgent ответ]\n" + answer + "\n")

        critic_input = CRITIC_PROMPT + "\n\nОтвет ResearchAgent:\n" + answer
        critic_resp = critic.invoke(critic_input).content.strip()

        print("[CriticAgent оценка]\n" + critic_resp + "\n")

        if critic_resp == "OK":
            print("✅ CriticAgent: OK — завершаем.\n")
            return answer

        if critic_resp.startswith("IMPROVE:"):
            feedback = critic_resp.replace("IMPROVE:", "", 1).strip()
        else:
            feedback = critic_resp.strip()

    print("⚠️ Достигнут лимит итераций, возвращаю последний ответ.\n")
    return answer

