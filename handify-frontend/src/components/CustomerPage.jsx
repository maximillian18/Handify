import { useEffect, useRef, useState } from 'react'
import { Video, Send, Trash } from './icons'
import useChat, { formatHistory, lastText } from './useChat'

const STEPS = [
  {
    title: '1. Siapkan Diri di Depan Layar',
    body: 'Persiapkanlah diri di depan kamera sebelum menekan tombol "Mulai Rekam". Setelah sudah siap, tekan tombol "Mulai Rekam" untuk memulai proses penerjemahan.',
  },
  {
    title: '2. Mulai berbahasa isyarat',
    body: 'Mulai berbahasa isyarat untuk memilih produk dan jumlah produk yang ingin dibeli. Peragakan "Batal" jika ingin membatalkan produk, dan "Ulang" jika ingin mengulang pesanan.',
  },
  {
    title: '3. Periksa Ulang',
    body: 'Periksa ulang produk yang ingin dibeli dan tekan "Selesai" jika merasa sudah membeli produk yang dibutuhkan.',
  },
]

// ====== TITIK INTEGRASI AI ======
// Alamat server AI (lihat server.py di folder proyek AI/temanmu).
// Jalankan server itu dengan: python server.py  (default: ws://localhost:8000/ws)
const AI_WS_URL = 'ws://localhost:8000/ws'
// Seberapa sering frame kamera dikirim ke server AI (ms). 200ms = ~5 frame/detik.
const FRAME_INTERVAL_MS = 200
// Lebar maksimum frame yang dikirim ke server. Frame lebih kecil = kompres, kirim, dan
// deteksi lebih cepat. Koordinat landmark ternormalisasi (0..1), jadi kerangka tetap pas.
const MAX_SEND_WIDTH = 480
// Tampilan mirror (seperti selfie): true = tangan kananmu muncul di sisi kanan layar.
// Hanya memengaruhi TAMPILAN. Frame yang dikirim ke server tetap yang asli.
const MIRROR_VIEW = true

// Pasangan titik landmark tangan MediaPipe yang digambar sebagai garis
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
]

/**
 * Customer / "Pelanggan" view = landing page + the live translator workspace.
 */
export default function CustomerPage() {
  const [cameraOn, setCameraOn] = useState(false)
  const [recording, setRecording] = useState(false)
  const [translation, setTranslation] = useState('')
  const chat = useChat()                 // chat bersama kasir <-> pelanggan (via server)
  const cashierMsg = lastText(chat.messages, 'kasir')
  const history = formatHistory(chat.messages)
  const [aiStatus, setAiStatus] = useState('terputus') // 'terputus' | 'menghubungkan' | 'terhubung'
  const [aiLabel, setAiLabel] = useState('')            // label mentah hasil deteksi (untuk ditampilkan live)

  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const canvasRef = useRef(null)
  const overlayRef = useRef(null)
  const wsRef = useRef(null)
  const intervalRef = useRef(null)
  const lastStaticRef = useRef(null)
  const lastDynamicRef = useRef(null)
  const busyRef = useRef(false)       // true = masih menunggu balasan server
  const busySinceRef = useRef(0)
  const recordingRef = useRef(false)  // versi ref dari `recording` (dipakai di onclose)
  const retryRef = useRef(null)

  // ---- Camera control (real webcam preview) ----
  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      streamRef.current = stream
      if (videoRef.current) videoRef.current.srcObject = stream
      setCameraOn(true)
    } catch (err) {
      alert('Tidak dapat mengakses kamera.\n' + err.message)
    }
  }
  function stopCamera() {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraOn(false)
    stopSending()
  }
  const toggleCamera = () => (cameraOn ? stopCamera() : startCamera())

  // ---- Gambar kerangka tangan (landmark MediaPipe) di atas video ----
  // hands: [[ [x,y] x21 ], ...] dengan x,y 0..1 relatif ke frame asli kamera.
  function drawLandmarks(hands) {
    const canvas = overlayRef.current
    const video = videoRef.current
    if (!canvas || !video) return
    const cw = canvas.clientWidth
    const ch = canvas.clientHeight
    if (canvas.width !== cw) canvas.width = cw
    if (canvas.height !== ch) canvas.height = ch
    const ctx = canvas.getContext('2d')
    ctx.clearRect(0, 0, cw, ch)

    const vw = video.videoWidth
    const vh = video.videoHeight
    if (!hands || !hands.length || !vw || !vh) return

    // Video memakai object-fit: cover, jadi koordinat dipetakan dengan skala + offset yang sama
    const scale = Math.max(cw / vw, ch / vh)
    const dx = (cw - vw * scale) / 2
    const dy = (ch - vh * scale) / 2
    const pt = (p) => {
      const x = dx + p[0] * vw * scale
      return [MIRROR_VIEW ? cw - x : x, dy + p[1] * vh * scale]
    }

    ctx.lineWidth = 3
    ctx.strokeStyle = '#22c55e'
    ctx.fillStyle = '#ef4444'
    for (const hand of hands) {
      if (!hand || hand.length < 21) continue
      for (const [a, b] of HAND_CONNECTIONS) {
        const [x1, y1] = pt(hand[a])
        const [x2, y2] = pt(hand[b])
        ctx.beginPath()
        ctx.moveTo(x1, y1)
        ctx.lineTo(x2, y2)
        ctx.stroke()
      }
      for (const p of hand) {
        const [x, y] = pt(p)
        ctx.beginPath()
        ctx.arc(x, y, 4, 0, Math.PI * 2)
        ctx.fill()
      }
    }
  }

  // ---- Koneksi WebSocket ke server AI (server.py) ----
  function connectAI() {
    if (wsRef.current && wsRef.current.readyState <= 1) return // sudah ada / sedang connect
    setAiStatus('menghubungkan')
    const ws = new WebSocket(AI_WS_URL)

    ws.onopen = () => setAiStatus('terhubung')
    ws.onclose = () => {
      setAiStatus('terputus')
      busyRef.current = false
      if (recordingRef.current) {
        retryRef.current = setTimeout(connectAI, 1500)
      }
    }
    ws.onerror = () => setAiStatus('terputus')

    ws.onmessage = (event) => {
      let data
      try {
        data = JSON.parse(event.data)
      } catch {
        return
      }
      if (data.type !== 'result') return
      busyRef.current = false
      // Kirim frame berikutnya segera setelah balasan tiba (tanpa menunggu timer),
      // selama masih merekam. Mengurangi jeda tunggu antar frame.
      if (intervalRef.current) setTimeout(sendFrame, 0)

      drawLandmarks(data.landmarks) // kosong/undefined -> kerangka dihapus

      if (data.n_hands === 0) {
        // tangan tidak terdeteksi -> reset agar label yang sama bisa muncul lagi nanti
        lastStaticRef.current = null
        lastDynamicRef.current = null
        setAiLabel('')
        return
      }

      const staticHit = data.static   // [label, confidence] | null
      const dynamicHit = data.dynamic // [label, confidence] | null

      const fmt = (g) => `${g[0]} (${Math.round(g[1] * 100)}%)`
      if (staticHit) setAiLabel(fmt(staticHit))
      else if (dynamicHit) setAiLabel(fmt(dynamicHit))
      else if (data.dynamic_guess) setAiLabel('tidak yakin: ' + fmt(data.dynamic_guess))
      else if (data.static_guess) setAiLabel('tidak yakin: ' + fmt(data.static_guess))

      // Tambahkan ke kotak Terjemahan hanya saat labelnya BARU (bukan setiap frame),
      // supaya tidak terus berulang selama tangan diam / gerakan masih tertahan.
      if (dynamicHit && dynamicHit[0] !== lastDynamicRef.current) {
        lastDynamicRef.current = dynamicHit[0]
        appendWord(dynamicHit[0])
      }
      if (staticHit && staticHit[0] !== lastStaticRef.current) {
        lastStaticRef.current = staticHit[0]
        appendWord(staticHit[0])
      }
    }

    wsRef.current = ws
  }
  function disconnectAI() {
    recordingRef.current = false
    clearTimeout(retryRef.current)
    wsRef.current?.close()
    wsRef.current = null
    setAiStatus('terputus')
  }

  function appendWord(word) {
    setTranslation((prev) => (prev ? prev.trim() + ' ' + word : word))
  }

  // ---- Kirim frame kamera ke server AI secara berkala ----
  function sendFrame() {
    const video = videoRef.current
    const canvas = canvasRef.current
    const ws = wsRef.current
    if (!video || !canvas || !ws || ws.readyState !== WebSocket.OPEN) return
    if (!video.videoWidth) return // video belum siap
    if (busyRef.current && Date.now() - busySinceRef.current < 2000) return // masih menunggu balasan

    const scale = Math.min(1, MAX_SEND_WIDTH / video.videoWidth)
    canvas.width = Math.round(video.videoWidth * scale)
    canvas.height = Math.round(video.videoHeight * scale)
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    const dataUrl = canvas.toDataURL('image/jpeg', 0.6)
    busyRef.current = true
    busySinceRef.current = Date.now()
    ws.send(JSON.stringify({ frame: dataUrl }))
  }
  function startSending() {
    stopSending()
    intervalRef.current = setInterval(sendFrame, FRAME_INTERVAL_MS)
  }
  function stopSending() {
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = null
    }
    drawLandmarks(null)
  }

  async function toggleRecord() {
    if (recording) {
      recordingRef.current = false
      clearTimeout(retryRef.current)
      setRecording(false)
      stopSending()
      return
    }
    if (!cameraOn) await startCamera()
    recordingRef.current = true
    connectAI()
    setRecording(true)
    startSending()
  }

  // ---- Translation panel actions ----
  function kirim() {
    const text = translation.trim()
    if (!text) return
    if (!chat.send('pelanggan', text)) {
      alert('Belum terhubung ke server. Pastikan server_bisindo.py berjalan.')
      return
    }
    setTranslation('')
  }
  function hapus() {
    setTranslation('')
    lastStaticRef.current = null
    lastDynamicRef.current = null
  }

  // Bersihkan kamera, pengiriman frame, dan koneksi AI saat halaman ditinggalkan
  useEffect(() => {
    return () => {
      stopCamera()
      disconnectAI()
    }
  }, [])

  return (
    <>
      {/* ---------- Hero ---------- */}
      <section className="hero">
        <span className="badge">Penerjemah Bahasa Isyarat di Minimarket</span>
        <h1>
          Semua Pantas Mendapatkan
          <span className="accent">Cara Berbelanja yang Lebih Mudah.</span>
        </h1>
        <p>Membuat belanja di minimarket lebih mudah dan lebih mudah diakses melalui pengenalan bahasa isyarat.</p>
      </section>

      {/* ---------- Cara Kerja ---------- */}
      <section className="section">
        <h2 className="section__title">Cara Kerja</h2>
        <div className="steps">
          {STEPS.map((s) => (
            <article className="step-card" key={s.title}>
              <h3>{s.title}</h3>
              <p>{s.body}</p>
            </article>
          ))}
        </div>
      </section>

      {/* ---------- Mari Terjemahkan ---------- */}
      <section className="section" id="translate">
        <h2 className="translate-title">Mari Terjemahkan!</h2>

        <div className="translate-grid">
          {/* LEFT column */}
          <div className="stack">
            <div className="card">
              <div className="cam-head">
                <span className="panel-label" style={{ margin: 0 }}>Kamera Kasir</span>
                <label className="toggle">
                  <span>Kamera Menyala</span>
                  <button
                    type="button"
                    className={'switch' + (cameraOn ? ' on' : '')}
                    onClick={toggleCamera}
                    aria-pressed={cameraOn}
                    aria-label="Nyalakan atau matikan kamera"
                  />
                </label>
              </div>

              <div className="cam-view">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  style={{ display: cameraOn ? 'block' : 'none', transform: MIRROR_VIEW ? 'scaleX(-1)' : 'none' }}
                />
                <canvas
                  ref={overlayRef}
                  style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
                />
                {!cameraOn && <span>Kamera mati</span>}
              </div>
              {/* Canvas tersembunyi, dipakai untuk mengambil snapshot frame yang dikirim ke AI */}
              <canvas ref={canvasRef} style={{ display: 'none' }} />

              <button className="btn btn--grad btn--block" style={{ marginTop: 16 }} onClick={toggleRecord}>
                <Video className="icon" /> {recording ? 'Berhenti Rekam' : 'Mulai Rekam'}
              </button>

              <div className="ai-status">
                <span className={'ai-dot ' + (aiStatus === 'terhubung' ? 'on' : '')} />
                <span>AI: {aiStatus}{aiLabel ? ` — terdeteksi: ${aiLabel}` : ''}</span>
              </div>
            </div>

            <div className="card">
              <span className="panel-label">Pesan Dari Kasir</span>
              <textarea
                className="field"
                rows={3}
                readOnly
                value={cashierMsg}
                placeholder="Pesan dari kasir akan muncul di sini..."
              />
            </div>
          </div>

          {/* RIGHT column */}
          <div className="stack">
            <div className="card">
              <span className="panel-label">Terjemahan</span>
              <textarea
                className="field"
                rows={7}
                value={translation}
                onChange={(e) => setTranslation(e.target.value)}
                placeholder="Hasil terjemahan bahasa isyarat akan muncul di sini..."
              />
              <div className="translate-actions">
                <button className="btn btn--grad" onClick={kirim}>
                  Kirim <Send className="icon" />
                </button>
                <button className="icon-btn icon-btn--danger" onClick={hapus} title="Hapus" aria-label="Hapus terjemahan">
                  <Trash className="icon" />
                </button>
              </div>
            </div>

            <div className="card">
              <span className="panel-label">Riwayat Percakapan</span>
              <textarea
                className="field"
                rows={4}
                readOnly
                value={history}
                placeholder="Riwayat percakapan akan muncul di sini..."
              />
            </div>
          </div>
        </div>
      </section>
    </>
  )
}