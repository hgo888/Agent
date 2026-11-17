<script setup>
import { computed, ref } from 'vue'
import { marked } from 'marked'
import DOMPurify from 'dompurify'

const props = defineProps({
  message: { type: Object, required: true }
})

const emit = defineEmits(['feedback'])

marked.setOptions({ breaks: true, gfm: true })

const TONE = {
  rag_agent: 'jade',
  graphrag_agent: 'indigo',
  multi_model_agent: 'amber'
}

const REASONS = ['答错了', '没答到点', '数字不对', '说不清']

const showReasons = ref(false)
const fb = ref('')          // '' | 'up' | 'down'
const fbReason = ref('')

const canFeedback = computed(
  () =>
    props.message.role !== 'user' &&
    !props.message.pending &&
    !!props.message.content &&
    !props.message.error
)

function up() {
  if (fb.value || !canFeedback.value) return
  fb.value = 'up'
  emit('feedback', { value: 1, reason: '' })
}

function down() {
  if (fb.value || !canFeedback.value) return
  showReasons.value = true
}

function pick(reason) {
  if (fb.value) return
  fb.value = 'down'
  fbReason.value = reason
  showReasons.value = false
  emit('feedback', { value: -1, reason })
}

const tone = computed(() => TONE[props.message.route] || 'plain')
const routeName = computed(() => props.message.routeMeta?.name || props.message.route || '')
const engine = computed(() => props.message.routeMeta?.engine || '')

const html = computed(() => {
  const text = props.message.content || ''
  if (!text) return ''
  try {
    return DOMPurify.sanitize(marked.parse(text))
  } catch (err) {
    return DOMPurify.sanitize(text)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
  }
})
</script>

<template>
  <div
    class="msg"
    :class="[message.role === 'user' ? 'user' : 'bot', message.error ? 'err' : '']"
  >
    <div class="avatar" :class="message.role === 'user' ? 'me' : 'bot'">
      {{ message.role === 'user' ? '我' : 'AI' }}
    </div>

    <div class="bubble">
      <div v-if="message.role !== 'user'" class="meta-row">
        <span v-if="message.route" class="badge" :class="tone">{{ routeName }}</span>
        <span v-if="engine" class="badge plain">{{ engine }}</span>
        <span v-if="message.elapsed" class="meta-time">{{ message.elapsed }}s</span>
      </div>

      <div v-if="message.error" class="err-text">{{ message.error }}</div>

      <template v-else>
        <div v-if="message.pending && !message.content" class="thinking">
          <span class="dots"><i></i><i></i><i></i></span>
          <span>{{ message.stageText || '处理中…' }}</span>
        </div>

        <div v-else-if="message.role === 'user'" class="user-text">{{ message.content }}</div>

        <div v-else class="md" v-html="html"></div>

        <div v-if="message.pending && message.content" class="thinking" style="margin-top: 8px">
          <span class="dots"><i></i><i></i><i></i></span>
          <span>正在输出…</span>
        </div>

        <div v-if="canFeedback" class="fb-row">
          <template v-if="!fb">
            <button class="fb-btn" title="有用" @click="up">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none">
                <path
                  d="M7 11v9H4.5A1.5 1.5 0 0 1 3 18.5v-6A1.5 1.5 0 0 1 4.5 11H7Zm0 0 4.2-7.2A1.6 1.6 0 0 1 14 4.6V9h4.3a2 2 0 0 1 2 2.4l-1.3 6A2 2 0 0 1 17 19H7"
                  stroke="currentColor"
                  stroke-width="1.6"
                  stroke-linejoin="round"
                />
              </svg>
            </button>
            <button class="fb-btn" title="有问题" @click="down">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none">
                <path
                  d="M7 13V4H4.5A1.5 1.5 0 0 0 3 5.5v6A1.5 1.5 0 0 0 4.5 13H7Zm0 0 4.2 7.2a1.6 1.6 0 0 0 2.8-.8V15h4.3a2 2 0 0 0 2-2.4l-1.3-6A2 2 0 0 0 17 5H7"
                  stroke="currentColor"
                  stroke-width="1.6"
                  stroke-linejoin="round"
                />
              </svg>
            </button>
          </template>

          <template v-else>
            <span class="fb-done">
              {{ fb === 'up' ? '已记录 · 有帮助' : `已记录 · ${fbReason}` }}
            </span>
          </template>
        </div>

        <div v-if="showReasons && !fb" class="fb-reasons">
          <span class="fb-hint">哪里不对？</span>
          <button v-for="r in REASONS" :key="r" class="fb-chip" @click="pick(r)">{{ r }}</button>
        </div>
      </template>
    </div>
  </div>
</template>
