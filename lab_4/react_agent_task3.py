import os

from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from tools.exa_search import search_web
from tools.file_append import append_to_file
from tools.rag_query import rag_query

load_dotenv()

SYSTEM_PROMPT = """Ты — ReAct-агент.
Работай по циклу Thought → Action → Observation → Thought → ... → Final.

Если вопрос научный/теоретический и относится к статьям/исследованиям/ArXiv — 
сначала используй rag_query.
Если RAG не даёт ответа или нужны актуальные новости/ссылки из интернета — 
используй search_web.
Правила выбора инструментов: - Если вопрос требует актуальной информации (
новости, события, “что сейчас”, “последнее”, ссылки) — используй инструмент 
search_web. - Если пользователь просит сохранить результат / заметку / лог — 
используй append_to_file. - Если можешь ответить без инструментов — отвечай 
сразу.

После вызова инструмента обязательно:
1) прочитай Observation
2) сделай вывод
3) дай финальный ответ пользователю (Final).
"""


def build_agent_with_rag() -> object:
    """Собирает ReAct-агента с инструментами."""
    llm = GigaChat(
        credentials=os.getenv('GIGACHAT_CREDENTIALS'),
        ca_bundle_file=os.getenv("GIGACHAT_CA_BUNDLE"),
        model=os.getenv('GIGACHAT_MODEL'),
        scope=os.getenv('GIGACHAT_SCOPE'),
        timeout=120
    )

    tools = [search_web, append_to_file, rag_query]
    memory = MemorySaver()
    agent = create_react_agent(model=llm, tools=tools, prompt=SYSTEM_PROMPT,
                               checkpointer=memory)
    return agent
