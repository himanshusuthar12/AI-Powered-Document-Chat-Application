from pathlib import Path

from langchain_core.documents import Document as LangChainDocument

from app.core.config import settings

_embeddings = None


def embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        _embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return _embeddings


def user_index_path(user_id: int) -> Path:
    path = Path(settings.vector_dir).resolve() / str(user_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def add_documents(user_id: int, documents: list[LangChainDocument]) -> None:
    from langchain_community.vectorstores import FAISS

    if not documents:
        raise ValueError("No readable text was found in the document")
    path = user_index_path(user_id)
    index_file = path / "index.faiss"
    if index_file.exists():
        store = FAISS.load_local(str(path), embeddings(), allow_dangerous_deserialization=True)
        store.add_documents(documents)
    else:
        store = FAISS.from_documents(documents, embeddings())
    store.save_local(str(path))


def replace_user_index(user_id: int, documents: list[LangChainDocument]) -> None:
    from langchain_community.vectorstores import FAISS

    path = user_index_path(user_id)
    for file in path.glob("index.*"):
        file.unlink(missing_ok=True)
    if documents:
        FAISS.from_documents(documents, embeddings()).save_local(str(path))


def search(user_id: int, question: str, limit: int = 5) -> list[LangChainDocument]:
    from langchain_community.vectorstores import FAISS

    path = user_index_path(user_id)
    if not (path / "index.faiss").exists():
        return []
    store = FAISS.load_local(str(path), embeddings(), allow_dangerous_deserialization=True)
    return store.similarity_search(question, k=limit)
