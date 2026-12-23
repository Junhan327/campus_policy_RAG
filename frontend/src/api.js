/** 调用后端问答接口 */
export async function askQuestion(question, topK = 5) {
  const resp = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k: topK }),
  });

  if (!resp.ok) {
    let detail = `请求失败（HTTP ${resp.status}）`;
    try {
      const data = await resp.json();
      if (data.detail) detail = data.detail;
    } catch {
      // 非 JSON 响应，使用默认提示
    }
    throw new Error(detail);
  }

  return resp.json();
}
