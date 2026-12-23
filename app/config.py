"""应用配置：从环境变量 / 项目根目录 .env 读取。"""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """配置项均可用环境变量覆盖；未设置时读取 .env。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # DeepSeek 对话模型
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    deepseek_thinking: bool = False  # 是否开启思考模式（开启会更慢、更费 token）

    # 可选的 OpenAI 兼容 embedding 服务（如阿里云百炼）
    embedding_base_url: str = ""
    embedding_api_key: SecretStr = SecretStr("")
    embedding_model: str = ""
    embedding_batch_size: int = 10  # 每请求最多文本条数（text-embedding-v4 上限 10，qwen3.7 上限 20）
    embedding_dimensions: int = 0  # 向量维度，0 = 使用模型默认

    # 向量库目录
    rag_persist_dir: str = "data/vector_store"


@lru_cache
def get_settings() -> Settings:
    return Settings()
