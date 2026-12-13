import { useState } from 'react'
import { Send, Trash } from './icons'
import useChat, { formatHistory, lastText } from './useChat'

/**
 * Admin / cashier view.
 * Send messages to the customer, read incoming customer messages, manage history.
 * Pesan dan riwayat dibagi lewat server (endpoint /chat di server_bisindo.py).
 */
export default function AdminPage() {
  const [message, setMessage] = useState('')
  const chat = useChat()

  const fromCustomer = lastText(chat.messages, 'pelanggan')
  const history = formatHistory(chat.messages)

  function kirim() {
    const text = message.trim()
    if (!text) return
    if (!chat.send('kasir', text)) {
      alert('Belum terhubung ke server. Pastikan server_bisindo.py berjalan.')
      return
    }
    setMessage('')
  }
  function clearMessage() {
    setMessage('')
  }
  function clearHistory() {
    if (window.confirm('Hapus seluruh riwayat percakapan?')) chat.clear()
  }

  return (
    <div className="admin-grid">
      {/* LEFT column */}
      <div className="stack">
        <div className="card">
          <span className="panel-label">Pesan Untuk Pelanggan</span>
          <textarea
            className="field"
            rows={10}
            value={message}
            onChange={(e) => setMessage(e.target.value)}
            placeholder="Tulis pesan untuk pelanggan..."
          />
          <div className="admin-actions">
            <button className="icon-btn icon-btn--danger" onClick={clearMessage} title="Bersihkan" aria-label="Bersihkan pesan">
              <Trash className="icon" />
            </button>
            <button className="btn btn--grad send-btn" onClick={kirim}>
              Kirim <Send className="icon" />
            </button>
          </div>
        </div>

        <button className="btn--danger-soft" onClick={clearHistory}>
          Hapus Riwayat Percakapan
        </button>
      </div>

      {/* RIGHT column */}
      <div className="stack">
        <div className="card">
          <span className="panel-label">Pesan Dari Pelanggan</span>
          <textarea
            className="field"
            rows={8}
            readOnly
            value={fromCustomer}
            placeholder="Pesan dari pelanggan akan muncul di sini..."
          />
        </div>

        <div className="card">
          <span className="panel-label">Riwayat Percakapan</span>
          <textarea
            className="field"
            rows={6}
            readOnly
            value={history}
            placeholder="Riwayat percakapan akan muncul di sini..."
          />
        </div>
      </div>
    </div>
  )
}
