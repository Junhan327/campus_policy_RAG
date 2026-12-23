"""配置读取与模型构造测试。"""

import pytest

from langchain_openai import OpenAIEmbeddings

from app.config import Settings
from app.services.rag import build_chat_model, build_embeddings


def test_settings_read_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DEEPSEEK_API_KEY=sk-test\n"
        "DEEPSEEK_MODEL=deepseek-v4-pro\n"
        "RAG_PERSIST_DIR=/tmp/rag-test\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)
    assert settings.deepseek_api_key.get_secret_value() == "sk-test"
    assert settings.deepseek_model == "deepseek-v4-pro"
    assert settings.rag_persist_dir == "/tmp/rag-test"


def test_build_chat_model_requires_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        build_chat_model(settings)


def test_build_chat_model_uses_deepseek_settings():
    settings = Settings(
        _env_file=None,
        deepseek_api_key="sk-test",
        deepseek_model="deepseek-flash",
    )
    model = build_chat_model(settings)
    assert model.model_name == "deepseek-flash"


def test_build_embeddings_uses_bailian_settings():
    settings = Settings(
        _env_file=None,
        embedding_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        embedding_api_key="sk-test",
        embedding_model="qwen3.7-text-embedding",
        embedding_batch_size=10,
        embedding_dimensions=1024,
    )
    embeddings = build_embeddings(settings)
    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.model == "qwen3.7-text-embedding"
    assert embeddings.chunk_size == 10
    assert embeddings.dimensions == 1024


def test_build_embeddings_requires_key_for_remote():
    settings = Settings(
        _env_file=None,
        embedding_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        embedding_api_key="",
        embedding_model="qwen3.7-text-embedding",
    )
    with pytest.raises(RuntimeError, match="EMBEDDING_API_KEY"):
        build_embeddings(settings)


def test_build_embeddings_allows_local_without_key():
    settings = Settings(
        _env_file=None,
        embedding_base_url="http://localhost:11434/v1",
        embedding_api_key="",
        embedding_model="bge-m3",
    )
    assert isinstance(build_embeddings(settings), OpenAIEmbeddings)
