<script setup>
import MarkdownIt from "markdown-it";

defineProps({
  message: { type: Object, required: true },
});

// html:false —— 转义原始 HTML，避免模型输出中的 HTML 被直接执行
const md = new MarkdownIt({ html: false, linkify: true, breaks: true });

function renderMarkdown(text) {
  return md.render(text || "");
}

function formatScore(score) {
  const n = Number(score);
  return Number.isFinite(n) ? n.toFixed(4) : "-";
}
</script>

<template>
  <div class="msg" :class="message.role">
    <template v-if="message.role === 'user'">
      <div class="bubble user-bubble">{{ message.content }}</div>
    </template>

    <template v-else>
      <div class="avatar" aria-hidden="true">AI</div>
      <div class="assistant-body">
        <div v-if="message.error" class="bubble error-bubble">{{ message.error }}</div>
        <template v-else>
          <div class="bubble assistant-bubble markdown" v-html="renderMarkdown(message.content)"></div>

          <div v-if="message.sources?.length" class="sources">
            <div class="sources-title">参考来源（{{ message.sources.length }}）</div>
            <details v-for="(src, i) in message.sources" :key="i" class="source-item">
              <summary>
                <span class="source-title">{{ src.title || src.source || "未命名来源" }}</span>
                <span class="source-score">相似度 {{ formatScore(src.score) }}</span>
              </summary>
              <div class="source-content">{{ src.content }}</div>
            </details>
          </div>
        </template>
      </div>
    </template>
  </div>
</template>
