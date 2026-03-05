import os

from dotenv import load_dotenv
from langchain.tools import tool
from pydantic import BaseModel, Field
from rag.rag_core import build_rag

load_dotenv()

_RAG = build_rag(
    chroma_dir=os.getenv("CHROMA_DIR"),
    collection_name=os.getenv("CHROMA_COLLECTION"),
    k=5,
    use_mmr=False,
)


class RagArgs(BaseModel):
    query: str = Field(..., description="Вопрос к базе знаний (статьи ArXiv)")
    max_sources: int = Field(3, description="Сколько источников показать "
                                            "(по умолчанию 3)")


@tool("rag_query", args_schema=RagArgs, description=(
        "Запрос к локальной базе знаний (RAG по статьям ArXiv из Chroma). "
        "Возвращает краткий ответ и список источников."
))
def rag_query(query: str, max_sources: int = 3) -> str:
    """
    Возвращает:
    - краткий ответ модели по контексту из статей
    - источники (metadata + фрагменты)
    """
    retriever = _RAG["retriever"]
    rag_chain = _RAG["rag_chain"]

    docs = retriever.invoke(query)
    resp = rag_chain.invoke(query)

    sources_lines = []
    for i, d in enumerate(docs[:max_sources], 1):
        meta = d.metadata or {}
        arxiv_id = meta.get("arxiv_id", "unknown")
        category = meta.get("category", "unknown")
        year = meta.get("year", "unknown")

        preview = d.page_content.replace("\n", " ")[:220] + "..."
        sources_lines.append(
            f"{i}) arxiv_id={arxiv_id}, category={category}, year={year}\n   {preview}"
        )

    answer = getattr(resp, "content", str(resp)).strip()

    return (
            "Ответ (RAG):\n"
            f"{answer}\n\n"
            "Источники:\n"
            + ("\n".join(
        sources_lines) if sources_lines else "Источники не найдены.")
    )
