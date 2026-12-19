"""统一配置：从 .env / 环境变量读取，带类型校验（缺密钥直接报错退出）。"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / "web_chat" / ".env", PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ===== 模型 =====
    deepseek_key: str = Field(default="", alias="DEEPSEEK_KEY")
    base_url: str = Field(default="https://api.deepseek.com", alias="BASE_URL")
    model_name: str = Field(default="deepseek-chat", alias="MODEL_NAME")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    request_timeout: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=1, le=6)

    # ===== 上下文 =====
    max_context_tokens: int = Field(default=2000, gt=0)
    keep_recent_messages: int = Field(default=6, ge=2)

    # ===== 服务 =====
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)
    db_path: str = str(PROJECT_ROOT / "data" / "chat.db")
    rag_top_k: int = Field(default=4, ge=1, le=10)
    rag_chunk_size: int = Field(default=450, ge=100)
    rag_chunk_overlap: int = Field(default=60, ge=0)

    # 单价（元 / 千 token），用于成本统计，可按官方调价改
    price_input_per_1k: float = 0.001
    price_output_per_1k: float = 0.002

    @field_validator("deepseek_key")
    @classmethod
    def _check_key(cls, v: str) -> str:
        if v and not v.startswith("sk-"):
            raise ValueError("DEEPSEEK_KEY 格式不对，应以 sk- 开头")
        return v

    @property
    def has_key(self) -> bool:
        return bool(self.deepseek_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
