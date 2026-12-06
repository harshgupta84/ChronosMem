from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://chronos:chronos@localhost:5432/chronosmem"

    # --- Gemini (google-genai SDK). Env names are case-insensitive: GEMINI_API_KEY etc. ---
    gemini_api_key: str = ""  # required unless google_genai_use_vertexai
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768  # must match the vector(N) columns (migration 0002)

    # Vertex AI instead of an AI Studio API key (same client code path).
    google_genai_use_vertexai: bool = False
    google_cloud_project: str = ""
    google_cloud_location: str = "us-central1"


settings = Settings()
