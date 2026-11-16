<script setup>
import { computed } from 'vue'

const props = defineProps({
  open: { type: Boolean, default: false },
  health: { type: Object, default: () => ({}) },
  meta: { type: Object, default: () => ({}) },
  balance: { type: Object, default: () => ({}) },
  presets: { type: Array, default: () => [] },
  busy: { type: Boolean, default: false }
})

const emit = defineEmits(['pick', 'new-chat'])

const idx = computed(() => props.meta.index || {})
const ready = computed(() => props.health.status === 'ready')

const fmt = (n) => (n === undefined || n === null ? '—' : Number(n).toLocaleString('zh-CN'))

const balanceText = computed(() => {
  const b = props.balance || {}
  if (b.ok === false) return '不可用'
  if (b.total === undefined) return '查询中…'
  return `¥ ${b.total}`
})

const statusText = computed(() => {
  const s = props.health.status
  if (s === 'ready') return props.health.seconds ? `就绪 · 加载 ${props.health.seconds}s` : '就绪'
  if (s === 'error') return '加载失败'
  return '正在加载知识库…'
})
</script>

<template>
  <aside class="side" :class="{ open }">
    <div class="brand">
      <div class="brand-mark">
        <svg width="19" height="19" viewBox="0 0 24 24" fill="none">
          <path
            d="M4 18c3.4-.8 5.4-3.4 7-8 1.2-3.3 2.8-5 5.6-5"
            stroke="white"
            stroke-width="1.9"
            stroke-linecap="round"
          />
          <circle cx="17.5" cy="16.5" r="2.4" fill="white" />
        </svg>
      </div>
      <div>
        <div class="brand-name">旅行知识中枢</div>
        <div class="brand-sub">LangGraph · Agentic RAG</div>
      </div>
    </div>

    <button class="btn-new" @click="emit('new-chat')">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
        <path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" />
      </svg>
      新建对话
    </button>

    <div class="side-block">
      <div class="side-title">
        <span>知识库索引</span>
        <span class="dot" :class="ready ? 'ready' : health.status === 'error' ? 'error' : 'loading'" />
      </div>
      <div class="stat-grid">
        <div class="stat">
          <div class="stat-num">{{ fmt(idx.entities) }}</div>
          <div class="stat-label">实体</div>
        </div>
        <div class="stat">
          <div class="stat-num">{{ fmt(idx.relationships) }}</div>
          <div class="stat-label">关系</div>
        </div>
        <div class="stat">
          <div class="stat-num">{{ fmt(idx.community_reports) }}</div>
          <div class="stat-label">社区报告</div>
        </div>
        <div class="stat">
          <div class="stat-num">{{ fmt(idx.text_units) }}</div>
          <div class="stat-label">文本单元</div>
        </div>
      </div>
      <div style="margin-top: 10px">
        <div class="kv"><span>Faiss 向量库</span><span>{{ fmt(idx.faiss_main) }} 条</span></div>
        <div class="kv"><span>多模态向量库</span><span>{{ fmt(idx.faiss_multimodal) }} 条</span></div>
        <div class="kv"><span>图社区</span><span>{{ fmt(idx.communities) }}</span></div>
      </div>
    </div>

    <div class="side-block">
      <div class="side-title">运行环境</div>
      <div class="kv"><span>对话模型</span><span>deepseek-chat</span></div>
      <div class="kv"><span>向量模型</span><span>text-embedding-v3</span></div>
      <div class="kv"><span>DeepSeek 余额</span><span>{{ balanceText }}</span></div>
      <div class="kv"><span>服务状态</span><span>{{ statusText }}</span></div>
    </div>

    <div class="side-block">
      <div class="side-title">推荐提问</div>
      <button
        v-for="item in presets"
        :key="item.question"
        class="preset"
        :disabled="busy || !ready"
        @click="emit('pick', item.question)"
      >
        <div class="preset-q">{{ item.question }}</div>
        <div class="preset-hint">{{ item.hint }}</div>
      </button>
    </div>

    <div class="side-foot">
      三条检索路径由中心化路由器自动分配，回答中的徽章显示本次实际调用的智能体。
    </div>
  </aside>
</template>
