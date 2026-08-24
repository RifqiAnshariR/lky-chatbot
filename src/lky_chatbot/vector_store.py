from typing import Any
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams


class VectorStoreManager:
    def __init__(self, client: QdrantClient, embedding: HuggingFaceEmbeddings):
        self.client = client
        self.embedding = embedding

    def _setup_vector_store(self, collection_name: str) -> QdrantVectorStore:
        if self.client.collection_exists(collection_name):
            return QdrantVectorStore(
                client=self.client,
                collection_name=collection_name,
                embedding=self.embedding,
            )

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=self.embedding._client.get_embedding_dimension(),  # type:ignore
                distance=Distance.COSINE,  # distance=Distance.DOT
            ),
        )

        return QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            embedding=self.embedding,
        )

    def add_documents(
        self,
        documents: list[Document],
        collection_name: str,
    ) -> None:
        uuids = [str(uuid4()) for _ in range(len(documents))]

        vector_store = self._setup_vector_store(collection_name)
        vector_store.add_documents(documents=documents, ids=uuids)

    def retrieve_documents(
        self,
        collection_name: str,
        search_type: str,
        search_kwargs: dict[str, Any],
    ) -> VectorStoreRetriever:
        vector_store = self._setup_vector_store(collection_name)

        return vector_store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    def reset_collection(self, collection_name: str) -> None:
        if not self.client.collection_exists(collection_name):
            raise ValueError("Collection does not exist")

        self.client.delete_collection(collection_name)

    def close_connection(self) -> None:
        self.client.close()
