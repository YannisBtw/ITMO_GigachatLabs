import os

from dotenv import load_dotenv
from exa_py import Exa
from langchain.tools import tool

load_dotenv()
exa = Exa(api_key=os.getenv("EXA_API_KEY"))


@tool(
    "search_web",
    description=(
            "Поиск информации в интернете через Exa Search API. "
            "Используй для получения актуальных данных, новостей, "
            "событий и информации вне базы знаний."
    ),
)
def search_web(query: str, max_results: int = 5) -> str:
    """
    Выполняет веб-поиск и возвращает краткий список результатов.
    """
    response = exa.search(query, num_results=max_results)

    items = []
    for r in response.results:
        snippet = (r.text or "")[:300].replace("\n", " ")
        items.append(f"{r.title}: {snippet} — {r.url}")

    return "\n".join(items) if items else "Ничего не найдено."
