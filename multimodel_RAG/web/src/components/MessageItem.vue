<script setup>
import { computed } from 'vue'
import { marked } from 'marked'
import DOMPurify from 'dompurify'

const props = defineProps({
  message: { type: Object, required: true }
})

marked.setOptions({ breaks: true, gfm: true })

const TONE = {
  rag_agent: 'jade',
  graphrag_agent: 'indigo',
  multi_model_agent: 'amber'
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
      </template>
    </div>
  </div>
</template>
