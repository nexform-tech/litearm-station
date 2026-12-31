import { describe, expect, it, vi } from 'vitest'
import { AssistantClient, type AssistantEvent } from './assistantClient'

function sseFrame(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
}

function streamResponse(chunks: string[]): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    },
  })
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

describe('AssistantClient', () => {
  it('streams chat events parsed from SSE, including frames split across chunks', async () => {
    const raw = [
      sseFrame('delta', { text: 'hello ' }),
      ': keep-alive\n\n',
      sseFrame('delta', { text: 'world' }),
      sseFrame('tool_call', { call_id: 'c1', name: 'get_status', args: {}, risk: 'safe' }),
      sseFrame('done', { message: { role: 'assistant', content: 'hello world' } }),
    ].join('')
    // Split on arbitrary boundaries so the parser has to buffer partial frames.
    const chunks = [raw.slice(0, 17), raw.slice(17, 64), raw.slice(64)]
    const fetchImpl = vi.fn(async () => streamResponse(chunks))
    const client = new AssistantClient({ fetchImpl: fetchImpl as unknown as typeof fetch })
    const events: AssistantEvent[] = []
    await client.chat('conv-1', 'hi', { onEvent: (event) => events.push(event) })

    const call = fetchImpl.mock.calls[0] as unknown as [string, RequestInit]
    expect(call[0]).toBe('/api/assistant/chat')
    expect(call[1].method).toBe('POST')
    expect(JSON.parse(String(call[1].body))).toEqual({ conversation_id: 'conv-1', message: 'hi' })

    expect(events.map((event) => event.event)).toEqual(['delta', 'delta', 'tool_call', 'done'])
    expect(events[0].data).toEqual({ text: 'hello ' })
    expect(events[2].data).toMatchObject({ call_id: 'c1', name: 'get_status' })
  })

  it('surfaces server error details for failed chat requests', async () => {
    const fetchImpl = vi.fn(async () => jsonResponse({ detail: 'conversation busy' }, 409))
    const client = new AssistantClient({ fetchImpl: fetchImpl as unknown as typeof fetch })
    await expect(client.chat('conv-1', 'hi', { onEvent: () => {} })).rejects.toThrow('conversation busy')
  })

  it('calls meta/new/session/confirm endpoints', async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === '/api/assistant/meta') {
        return jsonResponse({ enabled: true, configured: true, mode: 'echo', model: null })
      }
      if (url === '/api/assistant/new') return jsonResponse({ conversation_id: 'c1', welcome: ['hi'] })
      if (url === '/api/assistant/sessions/c1') {
        return jsonResponse({ conversation_id: 'c1', messages: [], welcome: ['hi'] })
      }
      if (url === '/api/assistant/confirm') return jsonResponse({ ok: false, code: 'no_pending_confirmation' })
      return jsonResponse({ detail: 'not found' }, 404)
    })
    const client = new AssistantClient({ fetchImpl: fetchImpl as unknown as typeof fetch })

    await expect(client.meta()).resolves.toMatchObject({ configured: true })
    await expect(client.newConversation()).resolves.toEqual({ conversation_id: 'c1', welcome: ['hi'] })
    await expect(client.getSession('c1')).resolves.toMatchObject({ conversation_id: 'c1' })
    await expect(client.confirm('c1', 'call_1', true)).resolves.toMatchObject({ ok: false })

    const confirmCall = fetchImpl.mock.calls[3] as unknown as [string, RequestInit]
    expect(confirmCall[0]).toBe('/api/assistant/confirm')
    expect(JSON.parse(String(confirmCall[1].body))).toEqual({
      conversation_id: 'c1',
      call_id: 'call_1',
      approved: true,
    })
  })
})
