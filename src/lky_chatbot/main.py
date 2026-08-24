from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import (
    SentenceTransformersTokenTextSplitter as TextSplitter,
)
from qdrant_client import QdrantClient

from lky_chatbot.config import config
from lky_chatbot.pdf_ingestor import clean_documents, pdf_loader, split_documents
from lky_chatbot.rag_graph import RAGGraph
from lky_chatbot.vector_store import VectorStoreManager


def _initialize_components():
    embedding = HuggingFaceEmbeddings(
        model_name=str(config.embedding_model_path),
        model_kwargs=config.embedding_model_kwargs,
        encode_kwargs=config.embedding_encode_kwargs,
    )

    vlm = ChatGoogleGenerativeAI(
        api_key=config.gemini_api_key,
        model=config.vlm_model_name,
        **config.vlm_model_params,
    )

    llm = ChatGoogleGenerativeAI(
        api_key=config.gemini_api_key,
        model=config.llm_model_name,
        **config.llm_model_params,
    )

    text_splitter = TextSplitter(
        model_name=str(config.embedding_model_path),
        model_kwargs=config.embedding_model_kwargs,
        tokens_per_chunk=config.tokens_per_chunk,
        chunk_overlap=config.chunk_overlap,
    )

    vector_store = VectorStoreManager(
        client=QdrantClient(
            url=config.qdrant_url,
            api_key=config.qdrant_service_api_key,
        ),
        embedding=embedding,
    )

    graph = RAGGraph(llm, vector_store)

    return vlm, text_splitter, vector_store, graph


def _ingest_data(file_paths, vlm, text_splitter, vector_store):
    documents = []
    for f in file_paths:
        loaded_docs = pdf_loader(str(f), vlm)
        documents.extend(loaded_docs)

    cleaned_documents = [clean_documents(d) for d in documents]
    splitted_documents = split_documents(text_splitter, cleaned_documents)

    vector_store.add_documents(
        documents=splitted_documents,
        collection_name=config.collection_name,
    )


def _start_chat_loop(graph):
    print("Type 'quit' to end this talk")

    while True:
        question = input("Your question: ")

        if question.strip().lower() in ["quit"]:
            print("Thank you!")
            break

        if not question.strip():
            continue

        response = graph.invoke(
            question=question,
            collection_name=config.collection_name,
            search_type=config.search_type,
            search_kwargs=config.search_kwargs,
        )

        print(f"\nLKY: {response}")
        print("-" * 100)


def main():
    vlm, text_splitter, vector_store, graph = _initialize_components()

    file_paths = list(config.data_dir.glob("*.pdf"))
    if not file_paths:
        print(f"No file found in: {config.data_dir}")
        return

    _ingest_data(file_paths, vlm, text_splitter, vector_store)

    _start_chat_loop(graph)


if __name__ == "__main__":
    main()
