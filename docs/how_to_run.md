1. Fulfill the prerequisites software declared on docs/prerequisites.md
2. Make .env file on root project contains variables declared on docs/env_variables.md
3. On terminal:
    - `docker compose up -d`
    - `uv sync --no-dev` without dev deps, or `uv sync` with dev deps
    - `uv run scripts/download_embedding_model.py`
    - `uv run lky_chatbot`