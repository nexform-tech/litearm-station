import { createParser, type EventSourceMessage } from 'eventsource-parser'

export type AssistantRole = 'user' | 'assistant'

export interface ToolCallInfo {
  callId: string
  name: string
  args: Record<string, unknown>
  risk: string
  status: 'running' | 'done' | 'failed' | 'awaiting_confirm' | 'rejected'
  summary?: string
  description?: string
}

export interface AssistantMessage {
  id: string
  role: AssistantRole
  content: string
  toolCalls?: ToolCallInfo[]
}

export interface AssistantMeta {
  enabled: boolean
  configured: boolean
  mode: string
  model: string | null
}

export interface AssistantNewResponse {
  conversation_id: string
  welcome: string[]
}

export interface AssistantSessionResponse {
  conversation_id: string
  messages: { role: AssistantRole; content: string }[]
  welcome: string[]
}

export interface AssistantConfirmResponse {
  ok: boolean
  code?: string
  message?: string
}

export type AssistantEvent =
  | { event: 'delta'; data: { text: string } }
  | { event: 'tool_call'; data: { call_id: string; name: string; args?: Record<string, unknown>; risk?: string } }
  | { event: 'tool_result'; data: { call_id: string; ok: boolean; summary?: string } }
  | {
      event: 'confirm_required'
      data: { call_id: string; name: string; args?: Record<string, unknown>; description?: string }
    }
  | { event: 'done'; data: { message?: { role: AssistantRole; content: string } } }
  | { event: 'error'; data: { code: string; message: string } }

export interface ChatStreamOptions {
  signal?: AbortSignal
  onEvent: (event: AssistantEvent) => void
}

export interface AssistantClientOptions {
  fetchImpl?: typeof fetch
}

function detailMessage(payload: unknown, fallback: string): string {
  if (payload && typeof payload === 'object' && 'detail' in payload) {
    const detail = (payload as { detail: unknown }).detail
    if (typeof detail === 'string') return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      return String((detail as { message: unknown }).message)
    }
    if (detail !== undefined && detail !== null) return JSON.stringify(detail)
  }
  if (typeof payload === 'string' && payload) return payload
  return fallback
}

async function readErrorMessage(response: Response): Promise<string> {
  const text = await response.text().catch(() => '')
  if (text) {
    try {
      return detailMessage(JSON.parse(text) as unknown, text)
    } catch {
      return text
    }
  }
  return `HTTP ${response.status}`
}

export class AssistantClient {
  private fetchImpl: typeof fetch

  constructor(options: AssistantClientOptions = {}) {
    this.fetchImpl = options.fetchImpl ?? ((input, init) => fetch(input, init))
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = { Accept: 'application/json' }
    if (init.body !== undefined) headers['Content-Type'] = 'application/json'
    const response = await this.fetchImpl(path, {
      ...init,
      headers: { ...headers, ...(init.headers as Record<string, string> | undefined) },
    })
    const text = await response.text()
    let payload: unknown = null
    if (text) {
      try {
        payload = JSON.parse(text)
      } catch {
        payload = text
      }
    }
    if (!response.ok) throw new Error(detailMessage(payload, `HTTP ${response.status}`))
    return payload as T
  }

  private post<T>(path: string, body: unknown): Promise<T> {
    return this.request<T>(path, { method: 'POST', body: JSON.stringify(body) })
  }

  meta(): Promise<AssistantMeta> {
    return this.request<AssistantMeta>('/api/assistant/meta')
  }

  newConversation(): Promise<AssistantNewResponse> {
    return this.post<AssistantNewResponse>('/api/assistant/new', {})
  }

  getSession(conversationId: string): Promise<AssistantSessionResponse> {
    return this.request<AssistantSessionResponse>(`/api/assistant/sessions/${encodeURIComponent(conversationId)}`)
  }

  confirm(conversationId: string, callId: string, approved: boolean): Promise<AssistantConfirmResponse> {
    return this.post<AssistantConfirmResponse>('/api/assistant/confirm', {
      conversation_id: conversationId,
      call_id: callId,
      approved,
    })
  }

  async chat(conversationId: string, message: string, options: ChatStreamOptions): Promise<void> {
    const response = await this.fetchImpl('/api/assistant/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({ conversation_id: conversationId, message }),
      signal: options.signal,
    })
    if (!response.ok) throw new Error(await readErrorMessage(response))
    if (!response.body) throw new Error('streaming is not supported by this browser')

    const parser = createParser({
      onEvent: (msg: EventSourceMessage) => {
        if (!msg.event || !msg.data) return
        try {
          const data = JSON.parse(msg.data) as unknown
          options.onEvent({ event: msg.event, data } as AssistantEvent)
        } catch {
          // ignore malformed frames
        }
      },
    })
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    try {
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        if (value) parser.feed(decoder.decode(value, { stream: true }))
      }
      parser.feed(decoder.decode())
    } finally {
      try {
        reader.releaseLock()
      } catch {
        // reader already released or cancelled
      }
    }
  }
}

export const assistantClient = new AssistantClient()
