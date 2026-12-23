<script setup>
import { nextTick, ref } from "vue";
import { askQuestion } from "./api";
import MessageItem from "./components/MessageItem.vue";

const messages = ref([]);
const question = ref("");
const topK = ref(5);
const loading = ref(false);
const listEl = ref(null);
const inputEl = ref(null);

const examples = [
  "研究生如何申请宿舍？",
  "宿舍申请需要满足哪些条件？",
  "退宿和调换宿舍怎么办理？",
];

function scrollToBottom() {
  nextTick(() => {
    if (listEl.value) listEl.value.scrollTop = listEl.value.scrollHeight;
  });
}

async function send(text) {
  const q = (typeof text === "string" ? text : question.value).trim();
  if (!q || loading.value) return;

  messages.value.push({ role: "user", content: q });
  question.value = "";
  loading.value = true;
  scrollToBottom();

  try {
    const data = await askQuestion(q, topK.value);
    messages.value.push({
      role: "assistant",
      content: data.answer,
      sources: data.sources || [],
    });
  } catch (err) {
    messages.value.push({
      role: "assistant",
      content: "",
      error: err.message || "请求失败，请检查后端服务是否已启动",
    });
  } finally {
    loading.value = false;
    scrollToBottom();
    inputEl.value?.focus();
  }
}

function onKeydown(e) {
  // Enter 发送，Shift+Enter 换行；输入法组合输入时不触发发送
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  }
}
</script>

<template>
  <div class="app">
    <header class="header">
      <div class="header-inner">
        <h1>校园政策问答助手</h1>
      </div>
    </header>

    <main ref="listEl" class="chat">
      <div v-if="messages.length === 0" class="welcome">
        <h2>请提出你的问题</h2>
        <div class="examples">
          <button
            v-for="ex in examples"
            :key="ex"
            class="example-chip"
            type="button"
            @click="send(ex)"
          >
            {{ ex }}
          </button>
        </div>
      </div>

      <MessageItem v-for="(msg, i) in messages" :key="i" :message="msg" />

      <div v-if="loading" class="msg assistant">
        <div class="avatar" aria-hidden="true">AI</div>
        <div class="bubble assistant-bubble typing">
          正在检索政策资料并生成回答<span class="dots"><span>.</span><span>.</span><span>.</span></span>
        </div>
      </div>
    </main>

    <footer class="composer">
      <div class="composer-inner">
        <textarea
          ref="inputEl"
          v-model="question"
          rows="1"
          placeholder="输入你的问题，Enter 发送，Shift+Enter 换行"
          :disabled="loading"
          @keydown="onKeydown"
        ></textarea>

        <select v-model.number="topK" class="topk" title="每次检索的文档片段数量" :disabled="loading">
          <option :value="3">检索 3 段</option>
          <option :value="5">检索 5 段</option>
          <option :value="8">检索 8 段</option>
        </select>

        <button
          class="send-btn"
          type="button"
          :disabled="loading || !question.trim()"
          @click="send()"
        >
          {{ loading ? "回答中…" : "发送" }}
        </button>
      </div>
    </footer>
  </div>
</template>
