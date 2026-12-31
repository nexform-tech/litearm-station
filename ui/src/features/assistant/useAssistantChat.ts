import { useCallback, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import {
  assistantClient,
  type AssistantClient,
  type AssistantEvent,
  type AssistantMessage,
  type AssistantMeta,
  type ToolCallInfo,
} from './assistantClient'

const STORAGE_KEY = 'litearm.assistant.conversation_id'

export type AssistantStatus = 'idle' | 'streaming' | 'awaiting_confirm'

// Module-level handle so the always-available E-STOP can cancel an active turn.
let activeAbort: AbortController | null = null

export function abortActiveAssistantChat(): void {
  activeAbort?.abort()
}

function reportError(message: string, setError: (message: string) => void): void {
  setError(message)
  if (message) toast.error(message)
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

function isAbortError(err: unknown): boolean {
  if (typeof DOMException !== 'undefined' && err instanceof DOMException) return err.name === 'AbortError'
  return err instanceof Error && err.name === 'AbortError'
}

function readStoredConversation(): string | null {
  try {
    return window.localStorage.getItem(STORAGE_KEY)
  } catch {
    return null
  }
}

function storeConversation(id: string): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, id)
  } catch {
    // storage unavailable (private mode); conversation still works in memory
  }
}

let idCounter = 0
function nextMessageId(prefix: string): string {
  idCounter += 1
  return `${prefix}-${Date.now()}-${idCounter}`
}

function upsertToolCall(message: AssistantMessage, call: ToolCallInfo): AssistantMessage {
  const existing = message.toolCalls ?? []
  const found = existing.some((item) => item.callId === call.callId)
  const next = found
    ? existing.map((item) => (item.callId === call.callId ? { ...item, ...call } : item))
    : [...existing, call]
  return { ...message, toolCalls: next }
}

function resolveToolCall(message: AssistantMessage, callId: string, ok: boolean, summary?: string): AssistantMessage {
  const next = (message.toolCalls ?? []).map((item) =>
    item.callId === callId ? { ...item, status: ok ? ('done' as const) : ('failed' as const), summary } : item,
  )
  return { ...message, toolCalls: next }
}

export function useAssistantChat(client: AssistantClient = assistantClient) {
  const [meta, setMeta] = useState<AssistantMeta | null>(null)
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [messages, setMessages] = useState<AssistantMessage[]>([])
  const [welcome, setWelcome] = useState<string[]>([])
  const [status, setStatus] = useState<AssistantStatus>('idle')
  const [error, setError] = useState('')
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    const init = async () => {
      try {
        const metaRes = await client.meta()
        if (cancelled) return
        setMeta(metaRes)
        if (!metaRes.configured) return
        const stored = readStoredConversation()
        if (stored) {
          try {
            const session = await client.getSession(stored)
            if (cancelled) return
            setConversationId(stored)
            setWelcome(session.welcome ?? [])
            setMessages(
              session.messages.map((message, index) => ({
                id: `restored-${index}-${message.role}`,
                role: message.role,
                content: message.content,
              })),
            )
            return
          } catch {
            // stale conversation id: fall through and create a fresh one
          }
        }
        const created = await client.newConversation()
        if (cancelled) return
        storeConversation(created.conversation_id)
        setConversationId(created.conversation_id)
        setWelcome(created.welcome ?? [])
        setMessages([])
      } catch (err) {
        if (!cancelled) reportError(errorText(err), setError)
      }
    }
    void init()
    return () => {
      cancelled = true
    }
  }, [client])

  const reset = useCallback(async () => {
    abortRef.current?.abort()
    abortRef.current = null
    if (activeAbort) activeAbort = null
    setError('')
    setStatus('idle')
    try {
      const created = await client.newConversation()
      storeConversation(created.conversation_id)
      setConversationId(created.conversation_id)
      setWelcome(created.welcome ?? [])
      setMessages([])
    } catch (err) {
      reportError(errorText(err), setError)
    }
  }, [client])

  const stop = useCallback(() => {
    abortRef.current?.abort()
    if (activeAbort) activeAbort = null
  }, [])

  const send = useCallback(
    async (raw: string) => {
      const text = raw.trim()
      if (!text || !conversationId || status !== 'idle' || !meta?.configured) return
      const userMessage: AssistantMessage = { id: nextMessageId('user'), role: 'user', content: text }
      const assistantMessage: AssistantMessage = { id: nextMessageId('assistant'), role: 'assistant', content: '' }
      setMessages((prev) => [...prev, userMessage, assistantMessage])
      setStatus('streaming')
      setError('')

      const controller = new AbortController()
      abortRef.current = controller
      activeAbort = controller
      const patchAssistant = (patch: (message: AssistantMessage) => AssistantMessage) => {
        setMessages((prev) => prev.map((message) => (message.id === assistantMessage.id ? patch(message) : message)))
      }

      const handleEvent = (event: AssistantEvent) => {
        switch (event.event) {
          case 'delta':
            patchAssistant((message) => ({ ...message, content: message.content + event.data.text }))
            break
          case 'done': {
            const finalText = event.data.message?.content ?? ''
            if (finalText) {
              patchAssistant((message) => ({ ...message, content: message.content || finalText }))
            }
            break
          }
          case 'error':
            reportError(event.data.message || event.data.code, setError)
            break
          case 'tool_call': {
            const { call_id, name, args, risk } = event.data
            patchAssistant((message) =>
              upsertToolCall(message, {
                callId: call_id,
                name,
                args: args ?? {},
                risk: risk ?? 'safe',
                status: 'running',
              }),
            )
            break
          }
          case 'confirm_required': {
            const { call_id, name, args, description } = event.data
            setStatus('awaiting_confirm')
            patchAssistant((message) =>
              upsertToolCall(message, {
                callId: call_id,
                name,
                args: args ?? {},
                risk: 'confirm',
                status: 'awaiting_confirm',
                description,
              }),
            )
            break
          }
          case 'tool_result': {
            const { call_id, ok, summary } = event.data
            patchAssistant((message) => resolveToolCall(message, call_id, ok, summary))
            break
          }
        }
      }

      try {
        await client.chat(conversationId, text, { signal: controller.signal, onEvent: handleEvent })
      } catch (err) {
        if (!controller.signal.aborted && !isAbortError(err)) reportError(errorText(err), setError)
      } finally {
        if (abortRef.current === controller) abortRef.current = null
        if (activeAbort === controller) activeAbort = null
        setStatus('idle')
      }
    },
    [client, conversationId, meta, status],
  )

  const confirmTool = useCallback(
    async (callId: string, approved: boolean) => {
      if (!conversationId) return
      setError('')
      try {
        const result = await client.confirm(conversationId, callId, approved)
        if (!result.ok) {
          reportError(result.message || result.code || 'confirmation failed', setError)
          return
        }
        // Only resume the streaming state if the stream is still awaiting this decision.
        setStatus((prev) => (prev === 'awaiting_confirm' ? 'streaming' : prev))
        setMessages((prev) =>
          prev.map((message) => ({
            ...message,
            toolCalls: (message.toolCalls ?? []).map((call) =>
              call.callId === callId
                ? { ...call, status: approved ? ('running' as const) : ('rejected' as const) }
                : call,
            ),
          })),
        )
      } catch (err) {
        reportError(errorText(err), setError)
      }
    },
    [client, conversationId],
  )

  return {
    meta,
    conversationId,
    messages,
    welcome,
    status,
    error,
    configured: Boolean(meta?.configured),
    send,
    stop,
    reset,
    confirmTool,
  }
}
