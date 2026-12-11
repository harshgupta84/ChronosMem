from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://chronos:chronos@localhost:5432/chronosmem"

    # Who does structured generation (fact extraction): "gemini" or "bedrock".
    llm_provider: str = "gemini"
    # Who does embeddings: "gemini" or "bedrock" (Titan V2). Vectors from different
    # providers live in different spaces: switching needs a re-embed (batch repair pass).
    embedding_provider: str = "gemini"

    # --- Gemini (google-genai SDK). Env names are case-insensitive: GEMINI_API_KEY etc. ---
    gemini_api_key: str = ""  # required unless google_genai_use_vertexai
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 1024  # must match the vector(N) columns (migration 0004)
    # Retries on 429/5xx, and optional client-side pacing (0 = off). Set the RPMs to your
    # quota for bulk loads; 429s are still handled (server retryDelay + shared cooldown).
    gemini_max_attempts: int = 5
    gemini_rpm: int = 0
    gemini_embed_rpm: int = 0

    # Vertex AI instead of an AI Studio API key (same client code path).
    google_genai_use_vertexai: bool = False
    google_cloud_project: str = ""
    google_cloud_location: str = "us-central1"

    # --- Amazon Bedrock (Converse API). Credentials come from the standard AWS chain:
    # AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (/ AWS_SESSION_TOKEN) or AWS_PROFILE.
    aws_region: str = "us-east-1"
    # e.g. zai.glm-4.7 (on-demand) or us.amazon.nova-2-lite-v1:0 (cross-region profile).
    bedrock_model: str = "us.amazon.nova-2-lite-v1:0"
    bedrock_max_tokens: int = 4096
    bedrock_max_attempts: int = 8
    bedrock_rpm: int = 0  # set to your Converse requests-per-minute quota for bulk loads
    # Cache the system prompt (extraction rules + predicate vocabulary, ~2.5k tokens, the
    # same on every call) with a Converse cachePoint; cached reads are billed at a discount.
    # Applied only to models that accept it (Nova, Claude); e.g. GLM rejects it.
    bedrock_prompt_cache: bool = True
    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"
    bedrock_embed_rpm: int = 0  # Titan InvokeModel requests per minute; 0 = unpaced
    bedrock_embed_concurrency: int = 4  # Titan embeds one text per request


settings = Settings()
