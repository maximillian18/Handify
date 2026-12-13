# Handify — Front End

Front end untuk aplikasi **AI Penerjemah Bahasa Isyarat** (Inclusive Shopping Experience).
Dibuat dengan **React + Vite**.

## Menjalankan (VS Code + Node.js)

Butuh Node.js versi 18 atau lebih baru.

```bash
npm install     # sekali saja, memasang dependensi
npm run dev     # menjalankan di http://localhost:5173
```

Build untuk produksi: `npm run build` lalu `npm run preview`.

## Struktur File

```
handify-frontend/
├─ index.html
├─ package.json
├─ vite.config.js
└─ src/
   ├─ main.jsx            # entry point React
   ├─ App.jsx             # root + routing berdasarkan peran (role)
   ├─ App.css             # style komponen
   ├─ index.css           # token warna, font, reset global
   └─ components/
      ├─ Header.jsx       # navbar (Log In / Go Translate)
      ├─ Footer.jsx
      ├─ LoginModal.jsx   # halaman Login (modal)
      ├─ CustomerPage.jsx # halaman Pelanggan (landing + penerjemah)
      ├─ AdminPage.jsx    # halaman Admin / Kasir
      └─ icons.jsx        # ikon SVG
```

## Peran (Role) & Login

Harus login untuk mengakses peran berbeda. Untuk **demo** (tanpa backend):

- Email yang diawali **`admin`** (mis. `admin@toko.com`) → **Halaman Admin**
- Email lain (mis. `budi@mail.com`) → **Halaman Pelanggan**

Password boleh diisi apa saja saat demo.

## Untuk Teman (bagian AI / Backend)

Semua titik integrasi ditandai komentar di kode:

- `src/App.jsx` → `handleLogin()`: ganti dengan autentikasi asli (fetch ke API),
  kembalikan `role: 'admin' | 'customer'`.
- `src/components/CustomerPage.jsx` → `toggleRecord()`: mulai/berhenti mengirim
  frame kamera (`streamRef.current`) ke model. Hasil model → `setTranslation(teks)`.
- `kirim()` di kedua halaman: tempat mengirim pesan ke backend (mis. WebSocket)
  supaya pesan Pelanggan ↔ Admin tersambung secara real-time.

## Catatan

Dua teks mengikuti desain Figma apa adanya dan tampak **typo** — silakan perbaiki
bila perlu:
- Footer: "Inclusive Shopping Expirience" → *Experience*
- Admin: "Pesan Utuk Pelanggan" → *Untuk*
