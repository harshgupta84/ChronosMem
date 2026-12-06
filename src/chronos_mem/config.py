from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://chronos:chronos@localhost:5432/chronosmem"
    llm_provider: str = "openai"
    llm_api_key: str = ""
    embedding_dim: int = 1536


settings = Settings()
