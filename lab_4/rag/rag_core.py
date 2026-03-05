import os
from typing import List

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_gigachat.chat_models import GigaChat
from openai import OpenAI

load_dotenv()


class CustomEmbeddings(Embeddings):
    """Кастомный класс эмбеддингов для работы с API"""

    def __init__(self, client: OpenAI,
                 model: str = os.getenv("OPENAI_CLIENT_MODEL")):
        self.client = client
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Получение эмбеддингов для списка документов"""
        embeddings = []
        for text in texts:
            response = self.client.embeddings.create(
                input=[text],
                model=self.model
            )
            embeddings.append(response.data[0].embedding)
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Получение эмбеддинга для запроса"""
        response = self.client.embeddings.create(
            input=[text],
            model=self.model
        )
        return response.data[0].embedding


def format_docs(docs: List[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        parts.append(f"[Документ {i}]")
        parts.append(d.page_content)
        if d.metadata:
            parts.append(f"Метаданные: {d.metadata}")
        parts.append("")
    return "\n".join(parts)


PROMPT = """Ты — научный ассистент по статьям ArXiv.
Отвечай на русском и используй ТОЛЬКО контекст.
Если в контексте нет ответа — честно скажи, что данных недостаточно.

Контекст:
{context}

Вопрос: {question}

Ответ:"""

prompt = ChatPromptTemplate.from_template(PROMPT)


def build_rag(
        chroma_dir: str = "./chroma_db",
        collection_name: str = "arxiv_papers",
        k: int = 5,
        use_mmr: bool = False,
) -> dict:
    """
    Собирает vectorstore + retriever + rag_chain.
    """
    client = OpenAI(
        api_key=os.getenv("CLOUDRU_API_KEY"),
        base_url=os.getenv("CLOUDRU_BASE_URL"),
    )
    embeddings = CustomEmbeddings(client)

    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory=chroma_dir,
        embedding_function=embeddings,
    )

    if use_mmr:
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": max(20, k * 4),
                           "lambda_mult": 0.5},
        )
    else:
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    llm = GigaChat(
        credentials=os.getenv('GIGACHAT_CREDENTIALS'),
        ca_bundle_file=os.getenv("GIGACHAT_CA_BUNDLE"),
        model=os.getenv('GIGACHAT_MODEL'),
        scope=os.getenv('GIGACHAT_SCOPE'),
        timeout=120
    )

    rag_chain = (
            {"context": retriever | format_docs,
             "question": RunnablePassthrough()}
            | prompt
            | llm
    )

    return {"vectorstore": vectorstore, "retriever": retriever,
            "rag_chain": rag_chain}
