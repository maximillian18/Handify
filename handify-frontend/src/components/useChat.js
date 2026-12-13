import { useCallback, useEffect, useRef, useState } from 'react'

const CHAT_WS_URL = 'ws://localhost:8000/chat'

export default function useChat() {
  const [messages, setMessages] = useState([])
  const [connected, setConnected] = useState(false)
  const wsRef = useRef(null)

  useEffect(() => {
    let closed = false
    let timer = null

    function connect() {
      const ws = new WebSocket(CHAT_WS_URL)
      wsRef.current = ws
      ws.onopen = () => setConnected(true)
      ws.onmessage = (e) => {
        try {
          const d = JSON.parse(e.data)
          if (d.type === 'history') setMessages(d.messages || [])
        } catch {
        }
      }
      ws.onclose = () => {
        setConnected(false)
        if (!closed) timer = setTimeout(connect, 1500)
      }
      ws.onerror = () => ws.close()
    }

    connect()
    return () => {
      closed = true
      clearTimeout(timer)
      wsRef.current?.close()
    }
  }, [])

  const send = useCallback((from, text) => {
    const ws = wsRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN) return false
    ws.send(JSON.stringify({ type: 'send', from, text }))
    return true
  }, [])

  const clear = useCallback(() => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'clear' }))
  }, [])

  return { messages, connected, send, clear }
}

const LABEL = { kasir: 'Kasir', pelanggan: 'Pelanggan' }

export function formatHistory(messages) {
  return messages.map((m) => `${LABEL[m.from] || m.from}: ${m.text}`).join('\n')
}

export function lastText(messages, from) {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].from === from) return messages[i].text
  }
  return ''
}