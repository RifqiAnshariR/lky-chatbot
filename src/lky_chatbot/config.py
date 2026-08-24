from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Config(BaseSettings):
    # Paths
    data_dir: Path = ROOT_DIR / "data"
    model_dir: Path = ROOT_DIR / "models"

    @computed_field
    @property
    def embedding_model_path(self) -> Path:
        return self.model_dir / "sentence-transformers/all-mpnet-base-v2"

    # Ingestion
    vlm_model_name: str = "gemini-2.5-flash"
    vlm_model_params: dict[str, Any] = {
        "temperature": 0,
        "timeout": 30,
        "max_retries": 2,
    }

    embedding_model_kwargs: dict[str, Any] = {"device": "cpu"}
    embedding_encode_kwargs: dict[str, Any] = {"normalize_embeddings": False}

    tokens_per_chunk: int = 200
    chunk_overlap: int = 30

    # Retrieval
    llm_model_name: str = "gemini-3.1-flash-lite"
    llm_model_params: dict[str, Any] = {
        "temperature": 0,
        "max_tokens": 1024,
        "timeout": 30,
        "max_retries": 2,
    }

    search_type: str = "similarity_score_threshold"
    search_kwargs: dict[str, Any] = {"score_threshold": 0.5}

    # Storage
    collection_name: str = "default_collection"

    # Env
    qdrant_url: str
    qdrant_service_api_key: str
    gemini_api_key: str

    model_config = SettingsConfigDict(
        frozen=True,
        extra="ignore",
        env_file=ROOT_DIR / ".env",
    )


config = Config()  # type: ignore
