# Handify (Penerjemah Bahasa Isyarat BISINDO di Minimarket)

Handify menerjemahkan bahasa isyarat BISINDO dengan kosakata terbatas antara pelanggan dan kasir di minimarket.
Kamera menangkap tangan pelanggan, MediaPipe mengambil titik-titik tangan, lalu model AI akan menebak huruf, angka, atau kata.
Hasilnya akan tampil di website lokal (`http://localhost:5173`)

* **Backend (Python: library FastAPI dan WebSocket)** berada di file `"server_bisindo.py"` untuk menjalankan MediaPipe dan model AI.
* **Frontend (React + Vite)** berada di folder `"handify-frontend"` berisi halaman Pelanggan dan Kasir.
* Terdapat dua model AI: model statis (huruf dan angka) dan model dinamis / gerakan (kata).

## Cara Menjalankan Program

Program butuh dua terminal command prompt yang berjalan bersamaan (satu untuk backend, satu untuk frontend).
Versi Python yang dipakai: **3.10**

### 1. Persiapan (cukup dijalankan sekali saja):

**Di folder root project (`project_bisindo`)** [menggunakan command cd]:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Di folder frontend**:

```bash
cd handify-frontend
npm install
```

### 2. Command 2 terminal

#### Terminal 1 - Backend (AI)

```bash
cd project_bisindo
venv\Scripts\activate
uvicorn server_bisindo:app --port 8000
```

Server siap kalau muncul `Application startup complete`.
Frontend terhubung ke `ws://localhost:8000`.

#### Terminal 2 - Frontend (website)

```bash
cd project_bisindo\handify-frontend
npm run dev
```

Buka alamat yang ditampilkan Vite di terminal (`http://localhost:5173`).
