<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import MessageItem from './components/MessageItem.vue'
import SidePanel from './components/SidePanel.vue'

const FALLBACK_PRESETS = [
  { question: '从大理坐大巴到双廊需要多久？', route: 'rag_agent', hint: '事实类问题 · 向量检索' },
  { question: '从上海出发有哪些景点可以去？', route: 'graphrag_agent', hint: '归纳类问题 · 图谱检索' },
  { question: '香港有什么好玩的地方？', route: 'multi_model_agent', hint: '港澳台 · 多模态检索' }
]

const FALLBACK_ROUTES = {
  rag_agent: {
    name: '基础咨询智能体',
    engine: 'Faiss 向量检索',
    desc: '中国内陆旅游的事实类问题：交通、住宿、门票、线路、攻略',
    tone: 'jade'
  },
  graphrag_agent: {
    name: '深度分析智能体',
    engine: 'GraphRAG 知识图谱',
    desc: '跨地区比较、主题归纳、多景点关联等需要全局视野的问题',
    tone: 'indigo'
  },
  multi_model_agent: {
    name: '港澳台多模态智能体',
    engine: '多模态检索',
    desc: '香港、澳门、台湾地区的旅游咨询',
    tone: 'amber'
  }
}

const messages = ref([])
const input = ref('')
const busy = ref(false)
const health = ref({ status: 'loading' })
const meta = ref({ index: {}, routes: {} })
const presets = ref(FALLBACK_PRESETS)
const sideOpen = ref(false)
const streamEl = ref(null)
const inputEl = ref(null)

let healthTimer = null
let typeTimer = null
let stickToBottom = true

const session = ref(uid())

const ready = computed(() => health.value.status === 'ready')
const routes = computed(() => {
  const map = meta.value.routes || {}
  return Object.keys(map).length ? map : FALLBACK_ROUTES
})
const flowCards = computed(() =>
  ['rag_agent', 'graphrag_agent', 'multi_model_agent'].map((key) => ({
    key,
    ...(routes.value[key] || FALLBACK_ROUTES[key])
  }))
)

const statusLabel = computed(() => {
  const s = health.value.status
  if (s === 'ready') return health.value.seconds ? `就绪 · 加载 ${health.value.seconds}s` : '就绪'
  if (s === 'error') return '后端未启动或加载失败'
  return '正在加载知识库…'
})

const topRoute = computed(() => {
  for (let i = messages.value.length - 1; i >= 0; i -= 1) {
    if (messages.value[i].route) return messages.value[i].route
  }
  return ''
})

function uid() {
  try {
    return crypto.randomUUID()
  } catch (err) {
    return `s-${Date.now()}-${Math.random().toString(16).slice(2)}`
  }
}

function scrollToBottom(force = false) {
  if (!force && !stickToBottom) return
  nextTick(() => {
    const el = streamEl.value
    if (el) el.scrollTop = el.scrollHeight
  })
}

function onStreamScroll() {
  const el = streamEl.value
  if (!el) return
  stickToBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 140
}

/* ------------------------------------------------------------ 服务信息 */
async function checkHealth() {
  try {
    const res = await fetch('/api/health', { cache: 'no-store' })
    health.value = await res.json()
    if (health.value.status === 'ready') {
      stopPolling()
      loadMeta()
    }
  } catch (err) {
    health.value = { status: 'error', error: '无法连接后端服务' }
  }
}

async function loadMeta() {
  try {
    const [m, p] = await Promise.all([
      fetch('/api/meta').then((r) => r.json()),
      fetch('/api/presets').then((r) => r.json())
    ])
    meta.value = m || { index: {}, routes: {} }
    if (Array.isArray(p?.items) && p.items.length) presets.value = p.items
  } catch (err) {
    /* 元信息失败不影响对话 */
  }
}

function stopPolling() {
  if (healthTimer) {
    clearInterval(healthTimer)
    healthTimer = null
  }
}

/* ------------------------------------------------------------ 发送与流解析 */
async function send(text) {
  const content = (typeof text === 'string' ? text : input.value).trim()
  if (!content || busy.value) return
  if (!ready.value) return

  input.value = ''
  stickToBottom = true
  sideOpen.value = false
  messages.value.push(
    reactive({
      id: uid(),
      role: 'user',
      content,
      ts: Date.now()
    })
  )

  const assistant = reactive({
    id: uid(),
    role: 'assistant',
    content: '',
    route: '',
    routeMeta: null,
    elapsed: 0,
    stageText: '正在判断该由哪位专家接手…',
    pending: true,
    error: '',
    requestId: '',
    question: content
  })
  messages.value.push(assistant)
  busy.value = true
  scrollToBottom(true)

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: session.value, message: content })
    })
    if (!resp.ok || !resp.body) {
      throw new Error(`服务返回 ${resp.status}，请确认后端已启动`)
    }

    const reader = resp.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let buffer = ''
    let answerText = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      let cut = buffer.indexOf('\n\n')
      while (cut >= 0) {
        const chunk = buffer.slice(0, cut).trim()
        buffer = buffer.slice(cut + 2)
        cut = buffer.indexOf('\n\n')
        if (!chunk.startsWith('data:')) continue

        let evt = null
        try {
          evt = JSON.parse(chunk.slice(5).trim())
        } catch (err) {
          continue
        }

        if (evt.type === 'stage') {
          assistant.stageText = evt.text || '处理中…'
          scrollToBottom()
        } else if (evt.type === 'routed') {
          assistant.route = evt.route
          assistant.routeMeta = evt.meta || FALLBACK_ROUTES[evt.route] || null
          scrollToBottom()
        } else if (evt.type === 'answer') {
          assistant.route = evt.route || assistant.route
          assistant.routeMeta =
            assistant.routeMeta || FALLBACK_ROUTES[evt.route] || null
          assistant.elapsed = evt.elapsed || 0
          assistant.requestId = evt.request_id || ''
          answerText = evt.content || ''
        } else if (evt.type === 'error') {
          assistant.error = evt.message || '未知错误'
        }
      }
    }

    if (assistant.error) {
      assistant.pending = false
    } else if (answerText) {
      await typeOut(assistant, answerText)
    } else {
      assistant.error = '没有收到有效回复，请换个问法再试'
      assistant.pending = false
    }
  } catch (err) {
    assistant.error = err?.message || String(err)
    assistant.pending = false
  } finally {
    busy.value = false
    assistant.pending = false
    scrollToBottom()
    nextTick(() => inputEl.value?.focus())
  }
}

function typeOut(message, fullText) {
  return new Promise((resolve) => {
    if (typeTimer) {
      clearInterval(typeTimer)
      typeTimer = null
    }
    const step = Math.max(6, Math.ceil(fullText.length / 55))
    let shown = 0
    typeTimer = setInterval(() => {
      shown = Math.min(fullText.length, shown + step)
      message.content = fullText.slice(0, shown)
      scrollToBottom()
      if (shown >= fullText.length) {
        clearInterval(typeTimer)
        typeTimer = null
        message.pending = false
        resolve()
      }
    }, 16)
  })
}

/* ------------------------------------------------------------ 交互 */
async function sendFeedback(msg, payload) {
  try {
    await fetch('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: session.value,
        request_id: msg.requestId || '',
        value: payload.value,
        reason: payload.reason || '',
        question: msg.question || ''
      })
    })
  } catch (err) {
    /* 反馈失败不影响对话，只是少了一条线上信号 */
  }
}

function onKeydown(event) {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault()
    send()
  }
}

function autoGrow() {
  const el = inputEl.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = `${Math.min(el.scrollHeight, 132)}px`
}

async function newChat() {
  const old = session.value
  messages.value = []
  session.value = uid()
  sideOpen.value = false
  try {
    await fetch('/api/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: old })
    })
  } catch (err) {
    /* 忽略 */
  }
  nextTick(() => inputEl.value?.focus())
}

watch(input, autoGrow)

onMounted(() => {
  checkHealth()
  healthTimer = setInterval(checkHealth, 2000)
  nextTick(() => inputEl.value?.focus())
})

onBeforeUnmount(() => {
  stopPolling()
  if (typeTimer) clearInterval(typeTimer)
})
</script>

<template>
  <div class="shell">
    <SidePanel
      :open="sideOpen"
      :health="health"
      :meta="meta"
      :presets="presets"
      :busy="busy"
      @pick="send"
      @new-chat="newChat"
    />

    <div class="scrim" :class="{ show: sideOpen }" @click="sideOpen = false" />

    <main class="main">
      <header class="topbar">
        <button class="ghost-btn menu-btn" @click="sideOpen = true" aria-label="打开侧栏">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
            <path d="M4 7h16M4 12h16M4 17h16" stroke="currentColor" stroke-width="2" stroke-linecap="round" />
          </svg>
        </button>

        <span class="status-pill">
          <span
            class="dot"
            :class="health.status === 'ready' ? 'ready' : health.status === 'error' ? 'error' : 'loading'"
          />
          {{ statusLabel }}
        </span>

        <span v-if="topRoute" class="badge" :class="routes[topRoute]?.tone || 'plain'">
          当前路径 · {{ routes[topRoute]?.name || topRoute }}
        </span>

        <div class="topbar-spacer" />

        <button v-if="messages.length" class="ghost-btn" @click="newChat">清空对话</button>
      </header>

      <section ref="streamEl" class="stream" @scroll="onStreamScroll">
        <div class="stream-inner">
          <div v-if="!messages.length" class="welcome">
            <span class="welcome-kicker">Agentic Multi-modal RAG</span>
            <h1>问一句，一个智能体按需调用工具</h1>
            <p>
              模型自己决定查哪个库、查几次：向量检索负责事实，知识图谱负责归纳，
              多模态检索负责港澳台；下方徽章只是本次实际调用的工具通道。
            </p>

            <div class="flow">
              <div v-for="card in flowCards" :key="card.key" class="flow-card">
                <span class="tag" :class="card.tone">{{ card.engine }}</span>
                <h3>{{ card.name }}</h3>
                <p>{{ card.desc }}</p>
              </div>
            </div>
          </div>

          <MessageItem
            v-for="msg in messages"
            :key="msg.id"
            :message="msg"
            @feedback="(payload) => sendFeedback(msg, payload)"
          />
        </div>
      </section>

      <footer class="composer">
        <div class="composer-inner">
          <div class="input-shell">
            <textarea
              ref="inputEl"
              v-model="input"
              rows="1"
              :placeholder="ready ? '问点什么，比如「从大理坐大巴到双廊需要多久？」' : '知识库加载中，请稍候…'"
              :disabled="!ready"
              @keydown="onKeydown"
            />
            <button class="send-btn" :disabled="!ready || busy || !input.trim()" @click="send()">
              <svg v-if="!busy" width="17" height="17" viewBox="0 0 24 24" fill="none">
                <path
                  d="M5 12h13M13 6l6 6-6 6"
                  stroke="currentColor"
                  stroke-width="2.1"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                />
              </svg>
              <svg v-else width="17" height="17" viewBox="0 0 24 24" fill="none">
                <circle cx="12" cy="12" r="8" stroke="currentColor" stroke-width="2" stroke-dasharray="38 14">
                  <animateTransform
                    attributeName="transform"
                    type="rotate"
                    from="0 12 12"
                    to="360 12 12"
                    dur="0.9s"
                    repeatCount="indefinite"
                  />
                </circle>
              </svg>
            </button>
          </div>
          <div class="hint-line">
            <span>Enter 发送 · Shift + Enter 换行</span>
            <span v-if="busy">智能体处理中，GraphRAG 路径约需 20~40 秒</span>
            <span v-else>同一会话内支持多轮追问</span>
          </div>
        </div>
      </footer>
    </main>
  </div>
</template>
