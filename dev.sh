#!/usr/bin/env bash
# 一键启动前后端开发服务：
#   后端 FastAPI → http://127.0.0.1:8000
#   前端 Vite    → http://localhost:5173
# 按 Ctrl+C 同时停止两个服务。

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BACKEND_PORT=8000
FRONTEND_PORT=5173
DOCS_DIR="${DOCS_DIR:-data/docs}"

# ---- 环境检查 ----
command -v uv >/dev/null 2>&1 || {
  echo "未找到 uv，请先安装：https://docs.astral.sh/uv/"
  exit 1
}
command -v npm >/dev/null 2>&1 || {
  echo "未找到 npm，请先安装 Node.js（>= 18）"
  exit 1
}

if [ ! -f .env ]; then
  echo "未找到 .env，已从 .env.example 复制，请填写 API Key 后重新运行。"
  cp .env.example .env
  exit 1
fi

if [ ! -d frontend/node_modules ]; then
  echo "[前端] 首次运行，安装依赖..."
  (cd frontend && npm install)
fi

# ---- 文档入库 ----
# 增量同步：只重新嵌入新增/修改的文档，并清理已删除文档的旧片段。
# 设置 SKIP_INGEST=1 可跳过（例如离线启动或只想看前端）。
if [ "${SKIP_INGEST:-0}" != "1" ]; then
  echo "[入库] 同步 ${DOCS_DIR} → 向量库..."
  uv run python -m app.ingest "$DOCS_DIR"
fi

# ---- 退出时清理 ----
cleanup() {
  echo ""
  echo "[停止] 正在关闭服务..."
  if [ -n "${BACKEND_PID:-}" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# ---- 启动后端 ----
echo "[后端] 启动 FastAPI → http://127.0.0.1:${BACKEND_PORT}"
uv run fastapi dev main.py --port "$BACKEND_PORT" &
BACKEND_PID=$!

# 等后端就绪后再启动前端（最多 30 秒）
for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "后端启动失败，请查看上方日志（常见原因：.env 未填 API Key）"
    exit 1
  fi
  sleep 1
done

# ---- 启动前端（前台运行）----
echo "[前端] 启动 Vite → http://localhost:${FRONTEND_PORT}"
cd frontend
npm run dev -- --port "$FRONTEND_PORT"
