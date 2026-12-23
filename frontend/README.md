# campus_policy_RAG 前端（Vue 3 + Vite）

## 启动

先把后端跑起来（项目根目录）：

```bash
uv run fastapi dev main.py
```

再启动前端：

```bash
cd frontend
npm install
npm run dev
```

打开 <http://localhost:5173>。

开发服务器已配置代理：`/api/*` 会转发到 `http://127.0.0.1:8000`（见 `vite.config.js`），
所以无需处理跨域。

## 构建

```bash
npm run build     # 产物在 frontend/dist/
```

## 文件说明

- `src/App.vue`：页面主体（聊天记录、输入框、示例问题）
- `src/components/MessageItem.vue`：单条消息气泡（Markdown 渲染）+ 参考来源折叠卡片
- `src/api.js`：调用 `POST /api/ask`
- `vite.config.js`：Vite 配置与 `/api` 代理

依赖说明：Vue 3 + Vite 6（兼容 Node 18+）+ markdown-it（渲染模型回答）。
