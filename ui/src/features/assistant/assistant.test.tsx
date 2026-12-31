import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import '@/i18n'
import { ControlBar } from '@/features/control/ControlBar'
import { stationClient } from '@/lib/stationClient'
import { AssistantClient } from './assistantClient'
import { AssistantModule } from './AssistantModule'

vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

const STORAGE_KEY = 'litearm.assistant.conversation_id'

function sseFrame(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

function sseResponse(frames: string[]): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) controller.enqueue(encoder.encode(frame))
      controller.close()
    },
  })
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
}

/** SSE response that sends one delta and then stays open until aborted. */
function hangingSseResponse(frame: string, signal?: AbortSignal | null): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(frame))
      signal?.addEventListener('abort', () => {
        controller.error(new DOMException('The operation was aborted.', 'AbortError'))
      })
    },
  })
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
}

interface MockServerOptions {
  configured?: boolean
  welcome?: string[]
  session?: { conversation_id: string; messages: { role: 'user' | 'assistant'; content: string }[]; welcome: string[] }
  onChat?: (init: RequestInit | undefined) => Response | Promise<Response>
  onConfirm?: (body: Record<string, unknown>) => Response | Promise<Response>
}

function makeClient(options: MockServerOptions = {}) {
  const state = { newCalls: 0, conversationId: 'conv-1' }
  const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    if (url === '/api/assistant/meta') {
      const configured = options.configured ?? true
      return jsonResponse({
        enabled: true,
        configured,
        mode: configured ? 'echo' : 'disabled',
        model: null,
      })
    }
    if (url === '/api/assistant/new') {
      state.newCalls += 1
      const id = state.newCalls === 1 ? state.conversationId : `conv-${state.newCalls}`
      return jsonResponse({ conversation_id: id, welcome: options.welcome ?? ['欢迎语'] })
    }
    if (url.startsWith('/api/assistant/sessions/')) {
      if (options.session) return jsonResponse(options.session)
      return jsonResponse({ detail: 'unknown conversation' }, 404)
    }
    if (url === '/api/assistant/chat') {
      return options.onChat ? options.onChat(init) : sseResponse([])
    }
    if (url === '/api/assistant/confirm') {
      const parsed = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
      if (options.onConfirm) return options.onConfirm(parsed)
      return jsonResponse({ ok: false, code: 'no_pending_confirmation', message: 'no pending tool confirmation' })
    }
    return jsonResponse({ detail: 'not found' }, 404)
  })
  const client = new AssistantClient({ fetchImpl: fetchImpl as unknown as typeof fetch })
  return { client, fetchImpl, state }
}

describe('AssistantModule', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  it('shows welcome, streams an assistant reply and renders markdown', async () => {
    const { client } = makeClient({
      welcome: ['今天想让我帮你的机械臂做点什么？'],
      onChat: () =>
        sseResponse([
          sseFrame('delta', { text: '**收到**' }),
          sseFrame('delta', { text: '：你好' }),
          sseFrame('done', { message: { role: 'assistant', content: '**收到**：你好' } }),
        ]),
    })
    render(<AssistantModule cameras={[]} client={client} />)

    expect(await screen.findByTestId('assistant-welcome')).toBeTruthy()
    expect(screen.getByText('今天想让我帮你的机械臂做点什么？')).toBeTruthy()

    const input = screen.getByTestId('assistant-input') as HTMLTextAreaElement
    fireEvent.change(input, { target: { value: '你好' } })
    fireEvent.click(screen.getByTestId('assistant-send'))

    await waitFor(() => expect(screen.getAllByTestId('msg-assistant').length).toBe(1))
    const assistant = screen.getAllByTestId('msg-assistant')[0]
    await waitFor(() => expect(assistant.textContent).toContain('收到：你好'))
    expect(within(assistant).getByText('收到').tagName).toBe('STRONG')
    expect(screen.getAllByTestId('msg-user')[0].textContent).toBe('你好')
    expect(screen.queryByTestId('assistant-welcome')).toBeNull()
    // Back to idle: send button is available again.
    await waitFor(() => expect(screen.getByTestId('assistant-send')).toBeTruthy())
  })

  it('stops a streaming reply, keeps partial text and shows no error', async () => {
    const { client } = makeClient({
      onChat: (init) => hangingSseResponse(sseFrame('delta', { text: '部分回复' }), init?.signal),
    })
    render(<AssistantModule cameras={[]} client={client} />)
    await screen.findByTestId('assistant-welcome')

    fireEvent.change(screen.getByTestId('assistant-input'), { target: { value: 'long task' } })
    fireEvent.click(screen.getByTestId('assistant-send'))

    await waitFor(() => expect(screen.getAllByTestId('msg-assistant')[0].textContent).toContain('部分回复'))
    fireEvent.click(screen.getByTestId('assistant-stop'))

    await waitFor(() => expect(screen.getByTestId('assistant-send')).toBeTruthy())
    expect(screen.getAllByTestId('msg-assistant')[0].textContent).toContain('部分回复')
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('new conversation clears messages and asks the server for a fresh id', async () => {
    const { client, fetchImpl, state } = makeClient({
      welcome: ['欢迎'],
      onChat: () => sseResponse([sseFrame('delta', { text: 'ok' }), sseFrame('done', {})]),
    })
    render(<AssistantModule cameras={[]} client={client} />)
    await screen.findByTestId('assistant-welcome')

    fireEvent.change(screen.getByTestId('assistant-input'), { target: { value: 'hi' } })
    fireEvent.click(screen.getByTestId('assistant-send'))
    await waitFor(() => expect(screen.getAllByTestId('msg-user').length).toBe(1))

    fireEvent.click(screen.getByTestId('assistant-new'))
    await waitFor(() => expect(screen.queryByTestId('msg-user')).toBeNull())
    expect(screen.getByTestId('assistant-welcome')).toBeTruthy()
    expect(state.newCalls).toBe(2)
    expect(window.localStorage.getItem(STORAGE_KEY)).toBe('conv-2')
    const newCalls = fetchImpl.mock.calls.filter((call) => String(call[0]) === '/api/assistant/new')
    expect(newCalls.length).toBe(2)
  })

  it('restores the stored conversation on reload', async () => {
    window.localStorage.setItem(STORAGE_KEY, 'stored')
    const { client, fetchImpl } = makeClient({
      session: {
        conversation_id: 'stored',
        messages: [
          { role: 'user', content: '以前的问题' },
          { role: 'assistant', content: '以前的回答' },
        ],
        welcome: ['欢迎回来'],
      },
    })
    render(<AssistantModule cameras={[]} client={client} />)
    await waitFor(() => expect(screen.getAllByTestId('msg-user')[0].textContent).toBe('以前的问题'))
    expect(screen.getAllByTestId('msg-assistant')[0].textContent).toContain('以前的回答')
    expect(fetchImpl.mock.calls.some((call) => String(call[0]) === '/api/assistant/new')).toBe(false)
  })

  it('disables the input and shows a hint when the assistant is not configured', async () => {
    const { client } = makeClient({ configured: false })
    render(<AssistantModule cameras={[]} client={client} />)
    await waitFor(() =>
      expect((screen.getByTestId('assistant-input') as HTMLTextAreaElement).disabled).toBe(true),
    )
    expect(screen.getByText(/未配置对话模型接口|not configured/i)).toBeTruthy()
  })

  it('renders the camera stream beside the chat and falls back to a placeholder', async () => {
    const { client } = makeClient()
    const { rerender } = render(<AssistantModule cameras={[]} client={client} />)
    await screen.findByTestId('assistant-welcome')
    expect(within(screen.getByTestId('camera-view')).getByText(/未配置相机|No cameras/i)).toBeTruthy()

    rerender(<AssistantModule cameras={['overhead']} client={client} />)
    const img = within(screen.getByTestId('camera-view')).getByRole('img') as HTMLImageElement
    expect(img.getAttribute('src')).toBe('/api/camera/overhead/mjpeg')
    fireEvent.error(img)
    expect(within(screen.getByTestId('camera-view')).getByText(/不可用|unavailable/i)).toBeTruthy()
  })

  it('shows an error event in the chat and as a toast', async () => {
    const { toast } = await import('sonner')
    const { client } = makeClient({
      onChat: () =>
        sseResponse([
          sseFrame('error', { code: 'provider_timeout', message: '模型请求超时' }),
          sseFrame('done', {}),
        ]),
    })
    render(<AssistantModule cameras={[]} client={client} />)
    await screen.findByTestId('assistant-welcome')
    fireEvent.change(screen.getByTestId('assistant-input'), { target: { value: 'hi' } })
    fireEvent.click(screen.getByTestId('assistant-send'))
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('模型请求超时'))
    expect(toast.error).toHaveBeenCalledWith('模型请求超时')
    await waitFor(() => expect(screen.getByTestId('assistant-send')).toBeTruthy())
  })

  it('renders confirm_required, confirms the tool call and continues streaming', async () => {
    const encoder = new TextEncoder()
    let push: ((frame: string) => void) | null = null
    let closeStream: (() => void) | null = null
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        push = (frame: string) => controller.enqueue(encoder.encode(frame))
        closeStream = () => controller.close()
        controller.enqueue(encoder.encode(sseFrame('tool_call', { call_id: 'c1', name: 'home', args: { action: 'home' }, risk: 'confirm' })))
        controller.enqueue(
          encoder.encode(
            sseFrame('confirm_required', {
              call_id: 'c1',
              name: 'home',
              args: { action: 'home' },
              description: '确认让机械臂回零到 home 姿态？',
            }),
          ),
        )
      },
    })
    const confirms: Record<string, unknown>[] = []
    const { client } = makeClient({
      onChat: () => new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
      onConfirm: (payload) => {
        confirms.push(payload)
        push?.(sseFrame('tool_result', { call_id: 'c1', ok: true, summary: 'home ok' }))
        push?.(sseFrame('delta', { text: '已回零' }))
        push?.(sseFrame('done', { message: { role: 'assistant', content: '已回零' } }))
        closeStream?.()
        return jsonResponse({ ok: true, conversation_id: 'conv-1', call_id: 'c1', approved: true })
      },
    })
    render(<AssistantModule cameras={[]} client={client} />)
    await screen.findByTestId('assistant-welcome')
    fireEvent.change(screen.getByTestId('assistant-input'), { target: { value: '回零' } })
    fireEvent.click(screen.getByTestId('assistant-send'))

    const confirmButton = await screen.findByTestId('tool-confirm-c1')
    expect(screen.getByTestId('tool-call-c1').textContent).toContain('确认让机械臂回零到 home 姿态？')
    expect(screen.getByTestId('tool-call-c1').textContent).toContain('home')
    fireEvent.click(confirmButton)

    await waitFor(() => expect(confirms.length).toBe(1))
    expect(confirms[0]).toEqual({ conversation_id: 'conv-1', call_id: 'c1', approved: true })
    await waitFor(() => expect(screen.getByTestId('msg-assistant').textContent).toContain('已回零'))
    expect(screen.queryByTestId('tool-confirm-c1')).toBeNull()
    await waitFor(() => expect(screen.getByTestId('assistant-send')).toBeTruthy())
  })

  it('rejects a confirmation without executing the tool', async () => {
    const confirms: Record<string, unknown>[] = []
    const { client } = makeClient({
      onChat: () =>
        sseResponse([
          sseFrame('confirm_required', { call_id: 'c2', name: 'home', args: {}, description: '确认回零？' }),
        ]),
      onConfirm: (payload) => {
        confirms.push(payload)
        return jsonResponse({ ok: true, conversation_id: 'conv-1', call_id: 'c2', approved: false })
      },
    })
    render(<AssistantModule cameras={[]} client={client} />)
    await screen.findByTestId('assistant-welcome')
    fireEvent.change(screen.getByTestId('assistant-input'), { target: { value: '回零' } })
    fireEvent.click(screen.getByTestId('assistant-send'))
    const rejectButton = await screen.findByTestId('tool-reject-c2')
    fireEvent.click(rejectButton)
    await waitFor(() => expect(confirms.length).toBe(1))
    expect(confirms[0]).toEqual({ conversation_id: 'conv-1', call_id: 'c2', approved: false })
    await waitFor(() => expect(screen.getByTestId('tool-call-c2').textContent).toMatch(/已取消|Cancelled/))
  })

  it('E-STOP aborts an active assistant stream and still sends the estop command', async () => {
    const controlSpy = vi
      .spyOn(stationClient, 'control')
      .mockResolvedValue({ ok: true, action: 'estop', state: 'safe_stop', message: 'estop' })
    const { client } = makeClient({
      onChat: (init) => hangingSseResponse(sseFrame('delta', { text: '执行中' }), init?.signal),
    })
    render(
      <>
        <AssistantModule cameras={[]} client={client} />
        <ControlBar dryRun={false} connected={true} />
      </>,
    )
    await screen.findByTestId('assistant-welcome')
    fireEvent.change(screen.getByTestId('assistant-input'), { target: { value: '开始' } })
    fireEvent.click(screen.getByTestId('assistant-send'))
    await waitFor(() => expect(screen.getAllByTestId('msg-assistant')[0].textContent).toContain('执行中'))

    fireEvent.click(screen.getByTestId('btn-estop'))
    await waitFor(() => expect(controlSpy).toHaveBeenCalledWith('estop'))
    // The aborted stream returns to idle, keeping the partial text and no error.
    await waitFor(() => expect(screen.getByTestId('assistant-send')).toBeTruthy())
    expect(screen.queryByRole('alert')).toBeNull()
    controlSpy.mockRestore()
  })
})
