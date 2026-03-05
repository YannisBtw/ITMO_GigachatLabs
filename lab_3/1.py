import pandas as pd
from openai import OpenAI
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_gigachat.chat_models import GigaChat
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from langchain_core.embeddings import Embeddings
from typing import List

import time


def load_embeddings_to_dataframe(filepath):
    """
    Загружает данные эмбеддингов из CSV файла в pandas DataFrame
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Загружено {len(df)} записей из файла {filepath}")
        print(f"Колонки: {df.columns.tolist()}")
        print(f"\nПервые 3 записи:")
        print(df.head(3))
        return df
    except Exception as e:
        print(f"Произошла ошибка при загрузке данных: {e}")
        return None


df = load_embeddings_to_dataframe("arxiv_embeddings202505211515.csv")
print(f"Размер датасета: {df.shape}")
print(f"\nТипы данных:\n{df.dtypes}")
print(f"\nПроверка пропущенных значений:\n{df.isnull().sum()}\n")

if "main_category" in df.columns:
    print("Статистика по основным категориям (доли):")
    print(df["main_category"].value_counts(normalize=True).head(20))

df_subset = df.sample(1000, random_state=1).copy()


def prepare_documents(df, limit=None):
    """
    Преобразует DataFrame в список документов LangChain
    """
    documents = []
    df_subset = df if limit is None else df.head(limit)

    for idx, row in df_subset.iterrows():
        page_content = ""

        if "title" in df.columns and pd.notna(row["title"]):
            page_content += f"Название: {row['title']}\n"
        if "abstract" in df.columns and pd.notna(row["abstract"]):
            page_content += f"Аннотация: {row['abstract']}\n"
        if "authors" in df.columns and pd.notna(row["authors"]):
            page_content += f"Авторы: {row['authors']}\n"

        metadata = {}
        if "main_category" in df.columns and pd.notna(row["main_category"]):
            metadata["category"] = row["main_category"]
        if "year" in df.columns and pd.notna(row["year"]):
            metadata["year"] = int(row["year"])
        if "article_id" in df.columns and pd.notna(row["article_id"]):
            metadata["arxiv_id"] = row["article_id"]

        documents.append(Document(
            page_content=page_content,
            metadata=metadata
        ))

    print(f"\nПодготовлено {len(documents)} документов")
    return documents


documents = prepare_documents(df_subset)
print("Пример документа:")
print(documents[0].page_content[:200])
print(documents[0].metadata)

client = OpenAI(
    api_key="ZmJhMjUwZTItMDg0ZC00N2E3LWIyNDktYjA4MTQyZGFmMGE4."
            "97f6d089a16317c3aa93b365eda739a8",
    base_url="https://foundation-models.api.cloud.ru/v1"
)


def get_embedding(text: str, model="BAAI/bge-m3") -> list:
    """Получает эмбеддинг текста"""
    response = client.embeddings.create(
        input=[text],
        model=model
    )
    return response.data[0].embedding


test_embedding = get_embedding("Тестовый запрос")
print(f"Размерность эмбеддинга: {len(test_embedding)}")


class CustomEmbeddings(Embeddings):
    """Кастомный класс эмбеддингов для работы с API"""

    def __init__(self, client, model="BAAI/bge-m3"):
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


embeddings = CustomEmbeddings(client)

# print("\nСоздание векторного хранилища...")
# vectorstore = Chroma.from_documents(
#     documents=documents,
#     embedding=embeddings,
#     collection_name="arxiv_papers",
#     persist_directory="./chroma_db"
# )
# print("Векторное хранилище успешно создано!")

print("\nПодключение к уже существующему векторному хранилищу...")
vectorstore = Chroma(
     collection_name="arxiv_papers",
     persist_directory="./chroma_db",
     embedding_function=embeddings
)
print("Векторное хранилище успешно загружено!")

test_query = "машинное обучение и нейронные сети"
results = vectorstore.similarity_search(test_query, k=3)
print(f"\nРезультаты поиска по запросу '{test_query}':")
for i, doc in enumerate(results, 1):
    print(f"\n{i}. {doc.page_content[:200]}...")
    print(f"   Метаданные: {doc.metadata}")

queries = {
    "NLP": "transformer models for natural language processing",
    "Graph Neural Networks": "graph neural networks for representation"
                             " learning",
    "Computer Vision": "convolutional neural networks for image classification",
    "Optimization": "gradient-based optimization methods for neural networks",
    "Mathematics": "analytical methods for solving differential equations",
    "Quantum Computing": "quantum algorithms and quantum circuits",
    "Reinforcement Learning": "reinforcement learning algorithms and policy"
                              " optimization",
    "Generative Models": "variational autoencoders and generative adversarial"
                         " networks",
}

for topic, query in queries.items():
    print("=" * 80)
    print(f"Topic: {topic}")
    print(f"Query: {query}")
    print("-" * 80)

    for k in [1, 3, 5]:
        print("-" * 80)
        print(f"k = {k}")

        try:
            docs_scores = vectorstore.similarity_search_with_score(query, k=k)
            for i, (doc, score) in enumerate(docs_scores, 1):
                print(f"\n{i}. score = {score:.4f}")
                print(doc.page_content[:200], "...")
                print("Metadata:", doc.metadata)
            print("\n")
        except Exception as e:
            print(f"Search error: {e}")

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

query = "глубокое обучение для обработки изображений"
retrieved_docs = retriever.invoke(query)

print(f"Найдено документов: {len(retrieved_docs)}")
for i, doc in enumerate(retrieved_docs, 1):
    print(f"\nДокумент {i}:")
    print(doc.page_content[:150] + "...")

retriever_mmr = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 20,
        "lambda_mult": 0.5})

query = "обработка естественного языка"
docs_similarity = retriever.invoke(query)
docs_mmr = retriever_mmr.invoke(query)

print("Сравнение результатов поиска:")
print("\n=== Similarity Search ===")
for i, doc in enumerate(docs_similarity[:3], 1):
    print(f"{i}. {doc.page_content[:100]}...")

print("\n=== MMR Search ===")
for i, doc in enumerate(docs_mmr[:3], 1):
    print(f"{i}. {doc.page_content[:100]}...")

retriever_threshold = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "score_threshold": 0.7,
        "k": 10
    }
)

for lm in [0.0, 0.5, 1.0]:
    retr_mmr = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": lm}
    )
    docs = retr_mmr.invoke("обработка естественного языка")
    print(f"\n=== lambda_mult = {lm} ===")
    for i, doc in enumerate(docs[:3], 1):
        print(f"{i}. {doc.page_content[:80]}...")


def compare_search_time(vectorstore, query: str, k: int = 5, n_runs: int = 3):
    """
    Сравнение времени работы разных типов поиска в векторном хранилище.
    """
    print("=" * 80)
    print(f"Сравнение времени поиска для запроса:\n{query}")
    print(f"k = {k}, число повторов для усреднения = {n_runs}")
    print("=" * 80)

    retr_similarity = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    start = time.time()
    for _ in range(n_runs):
        _ = retr_similarity.invoke(query)
    elapsed_similarity = (time.time() - start) / n_runs
    print(f"Среднее время similarity-поиска:       {elapsed_similarity} c")

    retr_mmr = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": max(k * 4, 10),
            "lambda_mult": 0.5,
        },
    )

    start = time.time()
    for _ in range(n_runs):
        _ = retr_mmr.invoke(query)
    elapsed_mmr = (time.time() - start) / n_runs
    print(f"Среднее время MMR-поиска:              {elapsed_mmr} c")

    start = time.time()
    for _ in range(n_runs):
        _ = vectorstore.similarity_search_with_score(query, k=k)
    elapsed_with_score = (time.time() - start) / n_runs
    print(f"Среднее время similarity_with_score:   {elapsed_with_score} c")
    print("-" * 80)


llm = GigaChat(
    credentials="YTViNDBiOGUtNzE2MS00MmQ1LWE5NmYtZjEzOWYwZjQzZjAxOmU3MTQzOGYxL"
                "Tc4ZWMtNDFkZS05MzkzLWIxNDQ4NThmMThkOQ==",
    ca_bundle_file="X:/Сertificates/russian_trusted_root_ca.cer",
    model='Gigachat-2-Max',
    scope='GIGACHAT_API_B2B',
    timeout=30
)

test_response = llm.invoke("Привет! Ответь кратко: что такое машинное"
                           " обучение?")
print(f"Ответ модели: {test_response.content}")

prompt_template = """Ты -- научный ассистент, специализирующийся на анализе
 научных статей.
Твоя задача -- отвечать на вопросы пользователя, основываясь ТОЛЬКО на
 предоставленном контексте из научных статей ArXiv.

Правила:
1. Используй только информацию из контекста ниже
2. Если в контексте нет информации для ответа, честно скажи об этом
3. Указывай, из каких статей взята информация (если есть метаданные)
4. Отвечай на русском языке, четко и структурированно
5. Если вопрос касается технических деталей, будь точным

Контекст из научных статей:
{context}

Вопрос пользователя: {question}

Ответ:"""

prompt = ChatPromptTemplate.from_template(prompt_template)


def format_docs(docs):
    """
    Форматирует список документов в единую строку контекста

    Args:
        docs: Список документов Document

    Returns:
        str: Форматированный контекст
    """
    context_parts = []
    for i, doc in enumerate(docs, 1):
        context_parts.append(f"[Документ {i}]")
        context_parts.append(doc.page_content)
        if doc.metadata:
            context_parts.append(f"Метаданные: {doc.metadata}")
        context_parts.append("")
    return "\n".join(context_parts)


test_docs = retriever.invoke("нейронные сети")
formatted_context = format_docs(test_docs[:2])
print("Пример форматированного контекста:")
print(formatted_context[:500] + "...")

rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
)

questions = [
    "Какие методы машинного обучения используются для обработки изображений?",
    "Расскажи о применении трансформеров в обработке естественного языка",
    "Какие существуют подходы к обучению нейронных сетей?"
]

print("=== Тестирование RAG-системы ===\n")
for i, question in enumerate(questions, 1):
    print(f"Вопрос {i}: {question}")
    print("-" * 80)
    try:
        response = rag_chain.invoke(question)
        print(f"Ответ: {response.content}\n")
    except Exception as e:
        print(f"Ошибка: {e}\n")


def interactive_rag_qa():
    print("=== Интерактивная RAG-система для научных статей ArXiv ===")
    print("Введите 'выход' для завершения\n")

    while True:
        question = input("Ваш вопрос: ").strip()

        if question.lower() in ['выход', 'exit', 'quit']:
            print("До свидания!")
            break

        if not question:
            continue

        try:
            docs = retriever.invoke(question)
            print(f"\n📚 Найдено релевантных документов: {len(docs)}")

            response = rag_chain.invoke(question)
            print(f"\n🤖 Ответ:\n{response.content}\n")

            show_sources = input(
                "Показать источники? (да/нет): ").strip().lower()
            if show_sources in ['да', 'yes', 'y', 'д']:
                print("\nИсточники:")
                for i, doc in enumerate(docs[:3], 1):
                    print(f"\n{i}. {doc.page_content[:200]}...")
                    print(f"   Метаданные: {doc.metadata}")

            print("\n" + "=" * 80 + "\n")

        except Exception as e:
            print(f"❌ Ошибка: {e}\n")


# interactive_rag_qa()


questions = [
    "Какие задачи обработки естественного языка решаются с помощью"
    " трансформеров?",
    "Как трансформеры используются для языкового моделирования?",

    "Какие архитектуры сверточных нейронных сетей применяются для классификации"
    " изображений?",
    "Как методы data augmentation помогают обучать модели компьютерного"
    " зрения?",

    "Для каких задач применяются графовые нейронные сети?",
    "В чем состоит принцип message passing в графовых нейронных сетях?",

    "В каких прикладных сценариях используются алгоритмы обучения"
    " с подкреплением?",
    "Чем отличаются value-based и policy-based подходы в обучении"
    " с подкреплением?",

    "Чем вариационные автоэнкодеры отличаются от генеративно-состязательных"
    " сетей?",
    "Какие задачи решаются при помощи диффузионных моделей?",
]

print("\n=== Эксперимент 1: RAG-система на разных темах ===\n")

for i, question in enumerate(questions, 1):
    print("=" * 80)
    print(f"Вопрос {i}: {question}")
    print("-" * 80)

    try:
        response = rag_chain.invoke(question)
        print(f"Ответ:\n{response.content}\n")
    except Exception as e:
        print(f"Ошибка при обработке вопроса: {e}\n")

print("\n=== Эксперимент 2: сравнение similarity и MMR в RAG ===\n")

retriever_similarity = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

retriever_mmr = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 20,
        "lambda_mult": 0.5,
    }
)

rag_chain_similarity = (
        {
            "context": retriever_similarity | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
)

rag_chain_mmr = (
        {
            "context": retriever_mmr | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
)

test_question = ("Расскажи о применении трансформеров в обработке естественного"
                 " языка")

print(f"Вопрос: {test_question}")
print("-" * 80)

try:
    response_sim = rag_chain_similarity.invoke(test_question)
    print("Ответ c similarity-поиском:\n")
    print(response_sim.content)
except Exception as e:
    print(f"Ошибка для similarity: {e}")

print("\n" + "-" * 80 + "\n")

try:
    response_mmr = rag_chain_mmr.invoke(test_question)
    print("Ответ c MMR-поиском:\n")
    print(response_mmr.content)
except Exception as e:
    print(f"Ошибка для MMR: {e}")

print("\n=== Эксперимент 3: RAG с фильтрацией по категории cs.CL"
      " (Computation and Language) ===\n")

retriever_nlp = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 5,
        "filter": {"category": "cs.CL"}
    }
)

rag_chain_nlp = (
        {
            "context": retriever_nlp | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
)

question_nlp = ("Какие методы используются для предобработки текстовых данных"
                " в NLP?")

print(f"Вопрос: {question_nlp}")
print("-" * 80)

try:
    response_nlp = rag_chain_nlp.invoke(question_nlp)
    print(response_nlp.content)
except Exception as e:
    print(f"Ошибка для фильтра по категории: {e}")
