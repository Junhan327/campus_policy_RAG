"""入库命令行工具：uv run python -m app.ingest data/docs [--reset]"""

import argparse

from app.config import get_settings
from app.services.rag import PlaceholderChatModel, RAGEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="将文档目录入库到向量库")
    parser.add_argument("path", help="文档目录路径（支持 .txt/.md）")
    parser.add_argument(
        "--persist-dir",
        default=None,
        help="向量库持久化目录（默认取 RAG_PERSIST_DIR，即 data/vector_store）",
    )
    parser.add_argument(
        "--reset", action="store_true", help="入库前清空向量库（更换 embedding 后使用）"
    )
    args = parser.parse_args()

    persist_dir = args.persist_dir or get_settings().rag_persist_dir
    # 入库不需要调用 LLM，避免未配置 DEEPSEEK_API_KEY 时无法入库
    engine = RAGEngine(persist_directory=persist_dir, llm=PlaceholderChatModel())
    if args.reset:
        engine.reset()
    count = engine.ingest_directory(args.path)
    print(f"入库完成：{count} 个片段 → {persist_dir}")


if __name__ == "__main__":
    main()
