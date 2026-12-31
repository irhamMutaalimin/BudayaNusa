# BudayaNusa

Asisten virtual edukasi seni dan budaya Nusantara berbasis **Retrieval-Augmented Generation (RAG)** dengan antarmuka **Streamlit**.

## Arsitektur & Teknologi

- **Antarmuka:** Streamlit (tema *warm editorial* dual light/dark)
- **LLM:** Google Gemini (`gemini-3.5-flash-lite`) melalui `langchain-google-genai`
- **Embedding lokal:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` melalui `langchain-huggingface` (berjalan di CPU, tanpa kuota API embedding)
- **Vector Store:** FAISS (`save_local` / `load_local` di folder `faiss_index/`)
- **Loader PDF:** PyMuPDF (`PyMuPDFLoader`)

## Dokumen Referensi

Letakkan dokumen PDF pada folder `documents/`:

- `Katalog_Warisan_Budaya_Takbenda_Indonesia_2018_(Buku_1).pdf`
- `UU No 5 Tahun 2017.pdf`

## Konfigurasi

1. Salin `.env.example` menjadi `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Isi `GOOGLE_API_KEY` pada file `.env` (atau gunakan `.streamlit/secrets.toml`).

   Variabel opsional:
   - `GEMINI_MODEL` (default: `gemini-3.5-flash-lite`)
   - `EMBEDDING_MODEL` (default: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)
   - `CHUNK_SIZE` (default: `1000`)
   - `CHUNK_OVERLAP` (default: `200`)
   - `RETRIEVAL_K` (default: `4`)
   - `RELEVANCE_THRESHOLD` (default: `0.30`)

> **Catatan:** Jangan mengubah `EMBEDDING_MODEL`, `CHUNK_SIZE`, atau `CHUNK_OVERLAP` jika ingin tetap memakai index FAISS yang sudah dibangun di `faiss_index/`.

## Menjalankan Aplikasi

Gunakan skrip launcher agar **selalu memakai virtual environment `.venv`** (menghindari `ModuleNotFoundError` akibat menjalankan `streamlit` global):

```powershell
.\run.ps1
```

Atau jalankan langsung lewat executable `.venv`:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Atau aktifkan `.venv` terlebih dahulu:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

> Anda juga dapat klik ganda `run.bat` pada Windows Explorer.

## Instalasi Ulang Dependensi

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
