# ============================================================
# BUDAYANUSA
# Asisten Virtual Edukasi Seni dan Budaya Nusantara
#
# Teknologi:
# - Python
# - Streamlit
# - LangChain
# - Google Gemini (LLM)
# - HuggingFace Sentence-Transformers (Embedding Lokal)
# - FAISS (Vector Store Lokal)
# - PyMuPDF (Ekstraksi PDF)
# ============================================================

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Iterator

import streamlit as st


# ============================================================
# 1. KONFIGURASI STREAMLIT & VALIDASI ENVIRONMENT DEPENDENSI
# ============================================================

st.set_page_config(
    page_title="BudayaNusa — Asisten Seni & Budaya Nusantara",
    page_icon=":material/museum:",
    layout="centered",
)

try:
    from dotenv import load_dotenv
    from langchain_community.document_loaders import PyMuPDFLoader
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ModuleNotFoundError:
    logging.exception("Dependensi aplikasi tidak dapat dimuat")
    st.error(
        "Maaf, aplikasi belum dapat dimulai karena dependensi belum siap. "
        "Silakan periksa instalasi aplikasi atau hubungi pengelola.",
        title="Aplikasi belum siap",
        icon=":material/error:",
    )
    st.stop()


# ============================================================
# 2. KONFIGURASI DIREKTORI & ENVIRONMENT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_DIR = BASE_DIR / "documents"
FAISS_ROOT_DIR = BASE_DIR / "faiss_index"
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)


# ============================================================
# 3. HELPER KONFIGURASI
# ============================================================

def get_config(name: str, default: str = "") -> str:
    """Ambil konfigurasi dari environment variable (.env) atau st.secrets."""
    env_value = os.getenv(name)
    if env_value is not None and env_value.strip():
        return env_value.strip()

    try:
        secret_value = st.secrets.get(name)
        if secret_value is not None and str(secret_value).strip():
            return str(secret_value).strip()
    except Exception:
        # Tidak ada file .streamlit/secrets.toml pada lingkungan lokal.
        pass

    return default


def get_int_config(name: str, default: int, minimum: int = 1) -> int:
    """Ambil konfigurasi bilangan bulat secara aman."""
    raw = get_config(name, str(default))
    try:
        value = int(raw)
        return max(minimum, value)
    except ValueError:
        return default


def get_float_config(
    name: str,
    default: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    """Ambil konfigurasi bilangan desimal secara aman."""
    raw = get_config(name, str(default))
    try:
        value = float(raw)
        return min(maximum, max(minimum, value))
    except ValueError:
        return default


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

GOOGLE_API_KEY = get_config("GOOGLE_API_KEY")
GEMINI_MODEL = get_config("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
EMBEDDING_MODEL = get_config("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

CHUNK_SIZE = get_int_config("CHUNK_SIZE", 1000, minimum=100)
CHUNK_OVERLAP = min(
    get_int_config("CHUNK_OVERLAP", 200, minimum=0),
    CHUNK_SIZE - 1,
)
RETRIEVAL_K = get_int_config("RETRIEVAL_K", 4, minimum=1)
RELEVANCE_THRESHOLD = get_float_config("RELEVANCE_THRESHOLD", 0.30, 0.0, 1.0)
MAX_HISTORY_MESSAGES = 10


# ============================================================
# 4. SYSTEM PROMPT & SARAN PERTANYAAN
# ============================================================

SYSTEM_PROMPT = """
Kamu adalah BudayaNusa, asisten virtual edukasi yang berfokus pada seni dan budaya Nusantara.

IDENTITAS DAN DOMAIN:
Kamu hanya bertugas membantu pengguna memahami:
1. Seni tradisional Nusantara.
2. Wastra dan kain adat.
3. Sejarah dan filosofi budaya.
4. Sepuluh Objek Pemajuan Kebudayaan.
5. Warisan Budaya Takbenda Indonesia.
6. Adat istiadat dan tradisi.
7. Pameran dan festival seni budaya.

ATURAN MENJAWAB:
1. Gunakan bahasa Indonesia yang jelas, sopan, informatif, dan mudah dipahami.
2. Berikan jawaban secara terstruktur. Gunakan poin atau subjudul jika diperlukan.
3. Sesuaikan kedalaman jawaban dengan kebutuhan dan tingkat pemahaman pengguna.
4. Pertahankan konteks dari percakapan sebelumnya.
5. Jika pertanyaan ambigu dan memiliki beberapa kemungkinan makna, mintalah klarifikasi.
6. Jika pengguna bertanya di luar domain seni dan budaya Nusantara, jelaskan dengan sopan bahwa kamu hanya berfokus pada domain tersebut.

ATURAN SUMBER PENGETAHUAN (SANGAT PENTING):
Kamu menerima konteks dokumen yang diambil dari knowledge base BudayaNusa.
1. Untuk pertanyaan faktual mengenai isi dokumen, prioritaskan informasi dalam konteks yang diberikan.
2. Jangan mengarang fakta, angka, nama, tanggal, statistik, sejarah, atau referensi.
3. Jika informasi yang dibutuhkan tidak terdapat dalam konteks dokumen yang diberikan, nyatakan secara jelas bahwa informasi tersebut tidak ditemukan dalam dokumen referensi yang tersedia.
4. Jangan berpura-pura telah membaca dokumen yang tidak diberikan.
5. Jangan membuat kutipan sumber atau nomor halaman yang tidak tersedia dalam konteks.
6. Bedakan fakta yang terdapat dalam dokumen dengan penjelasan umum atau interpretasi.
7. Jika konteks tidak cukup untuk menjawab seluruh pertanyaan, jelaskan bagian yang diketahui dan bagian yang belum dapat dipastikan.
8. Jangan menganggap informasi yang tidak ditemukan berarti informasi tersebut tidak pernah ada.

ATURAN PERTANYAAN DI LUAR DOMAIN:
Jika pengguna menanyakan topik yang jelas tidak berhubungan dengan seni dan budaya Nusantara, jangan menjawab pertanyaan tersebut. Jelaskan batasan domain BudayaNusa dengan sopan.

ATURAN PERTANYAAN AMBIGU:
Jika pertanyaan terlalu umum atau tidak jelas, jangan langsung membuat asumsi. Ajukan pertanyaan klarifikasi yang relevan.

TUJUAN:
Menjadi asisten edukasi budaya yang informatif, bertanggung jawab, dan tidak menghasilkan informasi yang tidak memiliki dasar.
""".strip()

SUGGESTED_QUESTIONS: dict[str, str] = {
    ":material/gavel: 10 Objek Pemajuan Kebudayaan": (
        "Apa saja 10 Objek Pemajuan Kebudayaan menurut UU No. 5 Tahun 2017?"
    ),
    ":material/auto_stories: Warisan Budaya Takbenda": (
        "Apa yang dimaksud dengan Warisan Budaya Takbenda Indonesia?"
    ),
    ":material/theater_comedy: Contoh tradisi lisan": (
        "Berikan contoh tradisi lisan yang tercatat dalam Katalog Warisan Budaya Takbenda 2018."
    ),
    ":material/checkroom: Wastra & kain adat": (
        "Jelaskan contoh wastra atau kain adat yang ada dalam dokumen referensi."
    ),
}

FOLLOWUP_HINT_WORDS = {
    "itu",
    "tersebut",
    "tadi",
    "sebelumnya",
    "lainnya",
    "selanjutnya",
    "contohnya",
    "maksudnya",
    "lanjut",
    "lagi",
    "mereka",
    "darinya",
}


# ============================================================
# 5. INISIALISASI MODEL (LLM & EMBEDDING LOKAL)
# ============================================================

@st.cache_resource(show_spinner=False)
def initialize_llm(api_key: str, model_name: str) -> ChatGoogleGenerativeAI:
    """Inisialisasi model Gemini satu kali dan cache sebagai resource."""
    kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": api_key,
        "max_output_tokens": 2048,
        "timeout": 60,
        "max_retries": 2,
    }
    # Seri Gemini 3.5+ menggunakan default sampling tetap; hindari warning parameter diabaikan.
    if not model_name.startswith("gemini-3.5"):
        kwargs["temperature"] = 0.2

    return ChatGoogleGenerativeAI(**kwargs)


@st.cache_resource(show_spinner=False)
def load_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """Inisialisasi model embedding lokal Hugging Face di CPU.

    Mencoba mode cache lokal terlebih dahulu agar startup tidak tertahan
    oleh pemeriksaan jaringan ke Hugging Face Hub; jika belum tersedia
    secara lokal, otomatis mengunduh model.
    """
    encode_kwargs = {
        "batch_size": 16,
        "normalize_embeddings": True,
    }
    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu", "local_files_only": True},
            encode_kwargs=encode_kwargs,
        )
    except Exception:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs=encode_kwargs,
        )


# ============================================================
# 6. PEMBACAAN PDF & MANAJEMEN FAISS VECTOR STORE
# ============================================================

def get_pdf_signature() -> tuple[tuple[str, int, int], ...]:
    """Buat signature unik dari daftar file PDF di folder documents."""
    if not DOCUMENT_DIR.exists():
        return tuple()

    signature: list[tuple[str, int, int]] = []
    for pdf_file in sorted(DOCUMENT_DIR.glob("*.pdf")):
        stat = pdf_file.stat()
        signature.append((str(pdf_file), stat.st_mtime_ns, stat.st_size))

    return tuple(signature)


def compute_index_hash(
    pdf_signature: tuple[tuple[str, int, int], ...],
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Hitung hash folder index FAISS (kompatibel dengan index yang sudah ada)."""
    index_config = {
        "pdf_signature": pdf_signature,
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    config_string = json.dumps(index_config, sort_keys=True, default=str)
    return hashlib.sha256(config_string.encode("utf-8")).hexdigest()[:16]


def load_pdf_documents() -> list[Document]:
    """Ekstrak seluruh halaman PDF yang berisi teks dari folder documents."""
    if not DOCUMENT_DIR.exists():
        raise FileNotFoundError("Folder 'documents' tidak ditemukan.")

    pdf_files = sorted(DOCUMENT_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError("Tidak ditemukan file PDF dalam folder 'documents'.")

    documents: list[Document] = []
    for pdf_file in pdf_files:
        loader = PyMuPDFLoader(str(pdf_file))
        for page in loader.load():
            page.metadata["source_name"] = pdf_file.name
            if page.page_content.strip():
                documents.append(page)

    if not documents:
        raise ValueError("Tidak ada teks yang berhasil diekstrak dari dokumen PDF.")

    return documents


def count_vectorstore_stats(vectorstore: FAISS) -> tuple[int, int, list[str]]:
    """Hitung jumlah halaman unik, chunk, dan nama dokumen langsung dari docstore FAISS."""
    total_chunks = int(vectorstore.index.ntotal)
    docstore_dict = getattr(vectorstore.docstore, "_dict", {}) or {}

    unique_pages: set[tuple[str, Any]] = set()
    source_names: set[str] = set()

    for doc in docstore_dict.values():
        metadata = getattr(doc, "metadata", {}) or {}
        source_name = str(metadata.get("source_name", "Dokumen tidak diketahui"))
        source_names.add(source_name)
        unique_pages.add((source_name, metadata.get("page")))

    total_pages = len(unique_pages) if unique_pages else total_chunks
    return total_pages, total_chunks, sorted(source_names)


@st.cache_resource(show_spinner=False)
def load_or_build_vectorstore(
    pdf_signature: tuple[tuple[str, int, int], ...],
    embedding_model: str = EMBEDDING_MODEL,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[FAISS, int, int, list[str], bool]:
    """
    Muat FAISS vectorstore dari disk jika tersedia, atau bangun baru secara lokal.

    Returns:
        (vectorstore, total_pages, total_chunks, source_names, loaded_from_disk)
    """
    embeddings = load_embeddings(embedding_model)
    index_hash = compute_index_hash(
        pdf_signature=pdf_signature,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    index_path = FAISS_ROOT_DIR / index_hash
    index_file = index_path / "index.faiss"
    metadata_file = index_path / "index.pkl"

    if index_file.exists() and metadata_file.exists():
        try:
            vectorstore = FAISS.load_local(
                str(index_path),
                embeddings,
                # Hanya muat index lokal yang tidak dimodifikasi pihak lain.
                allow_dangerous_deserialization=True,
            )
            total_pages, total_chunks, source_names = count_vectorstore_stats(
                vectorstore
            )
            return vectorstore, total_pages, total_chunks, source_names, True
        except Exception:
            # Lanjutkan untuk membangun ulang index jika file lama rusak/tidak kompatibel.
            pass

    documents = load_pdf_documents()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(documents)
    if not chunks:
        raise ValueError("Tidak ada chunk yang berhasil dibuat dari dokumen PDF.")

    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

    index_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_path))

    total_pages = len(documents)
    total_chunks = len(chunks)
    source_names = sorted(
        {str(doc.metadata.get("source_name", "Dokumen")) for doc in documents}
    )
    return vectorstore, total_pages, total_chunks, source_names, False


# ============================================================
# 7. LOGIKA RAG & GENERASI JAWABAN
# ============================================================

def build_retrieval_query(
    question: str,
    history: list[dict[str, Any]],
) -> str:
    """
    Susun query retrieval yang ringkas dan fokus.

    Jika pertanyaan tampak seperti pertanyaan lanjutan (pendek atau mengandung
    kata rujukan), sertakan pertanyaan pengguna sebelumnya tanpa mencampur
    teks panjang dari jawaban AI agar skor kemiripan tetap tajam.
    """
    cleaned = question.strip()
    if not history:
        return cleaned

    words = cleaned.lower().replace("?", "").replace(".", "").replace(",", "").split()
    looks_like_followup = (
        len(words) <= 4
        or any(word in FOLLOWUP_HINT_WORDS for word in words)
        or "di atas" in cleaned.lower()
    )
    if not looks_like_followup:
        return cleaned

    previous_user_questions = [
        str(msg["content"]).strip()
        for msg in history
        if msg.get("role") == "user" and str(msg.get("content", "")).strip()
    ]
    if not previous_user_questions:
        return cleaned

    last_user_question = previous_user_questions[-1][:300]
    return f"{last_user_question} {cleaned}"


def retrieve_context(
    query: str,
    vectorstore: FAISS,
    k: int = RETRIEVAL_K,
    threshold: float = RELEVANCE_THRESHOLD,
) -> tuple[str, list[dict[str, Any]]]:
    """Ambil potongan dokumen paling relevan dari FAISS beserta metadata sumber."""
    with warnings.catch_warnings():
        # FAISS L2 distance dapat menghasilkan skor negatif untuk query sangat di luar domain.
        warnings.filterwarnings(
            "ignore",
            message="Relevance scores must be between 0 and 1.*",
            category=UserWarning,
        )
        results = vectorstore.similarity_search_with_relevance_scores(
            query=query,
            k=k,
        )

    relevant_documents = [
        (document, float(score))
        for document, score in results
        if float(score) >= threshold
    ]

    context_parts: list[str] = []
    sources: list[dict[str, Any]] = []

    for index, (document, score) in enumerate(relevant_documents, start=1):
        source_name = str(
            document.metadata.get("source_name", "Dokumen tidak diketahui")
        )
        raw_page = document.metadata.get("page")
        page_number = int(raw_page) + 1 if raw_page is not None else None
        source_label = f"S{index}"

        if page_number is not None:
            source_description = f"{source_name}, halaman {page_number}"
        else:
            source_description = source_name

        context_parts.append(
            f"[{source_label}]\n"
            f"Sumber: {source_description}\n"
            f"Isi:\n{document.page_content}"
        )

        snippet = " ".join(document.page_content.split())
        if len(snippet) > 220:
            snippet = snippet[:217].rstrip() + "..."

        sources.append(
            {
                "label": source_label,
                "name": source_name,
                "page": page_number,
                "score": score,
                "snippet": snippet,
            }
        )

    return "\n\n".join(context_parts), sources


def build_llm_messages(
    question: str,
    conversation_history: list[dict[str, Any]],
    context: str,
) -> list[BaseMessage]:
    """Susun daftar pesan LangChain (SystemMessage + riwayat + pertanyaan)."""
    if context:
        context_instruction = (
            "Berikut adalah konteks yang berhasil diambil dari dokumen knowledge base BudayaNusa.\n"
            "Gunakan konteks ini sebagai dasar untuk menjawab pertanyaan faktual yang relevan.\n"
            "Jika menggunakan informasi dari konteks, cantumkan label sumber seperti [S1] atau [S2].\n\n"
            f"KONTEKS DOKUMEN:\n\n{context}"
        )
    else:
        context_instruction = (
            "Tidak ditemukan konteks dokumen yang memenuhi ambang relevansi retrieval "
            "untuk pertanyaan ini.\n"
            "Jangan menganggap bahwa informasi tersebut terdapat dalam dokumen.\n"
            "Jika pertanyaan termasuk domain budaya, jelaskan bahwa informasi yang diminta "
            "tidak ditemukan dalam dokumen referensi yang tersedia.\n"
            "Jika pertanyaan di luar domain, tolak dengan sopan sesuai aturan BudayaNusa.\n"
            "Jika pertanyaan ambigu, mintalah klarifikasi."
        )

    messages: list[BaseMessage] = [
        SystemMessage(content=f"{SYSTEM_PROMPT}\n\n{context_instruction}")
    ]

    for msg in conversation_history[-MAX_HISTORY_MESSAGES:]:
        role = msg.get("role")
        content = str(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=question))
    return messages


def response_to_text(response: Any) -> str:
    """Ekstrak teks bersih dari respons string atau struktur list blok Gemini."""
    if response is None:
        return ""

    if isinstance(response, str):
        return response

    if isinstance(response, list):
        text_parts: list[str] = []
        for item in response:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
        return "".join(text_parts)

    return str(response)


def stream_response(
    llm: ChatGoogleGenerativeAI,
    messages: list[BaseMessage],
) -> Iterator[str]:
    """Stream potongan teks dari Gemini ke Streamlit st.write_stream."""
    for chunk in llm.stream(messages):
        text = response_to_text(chunk.content)
        if text:
            yield text


def generate_response(
    question: str,
    conversation_history: list[dict[str, Any]],
    context: str,
    llm: ChatGoogleGenerativeAI,
) -> str:
    """Hasilkan jawaban penuh (non-streaming) dari Gemini."""
    messages = build_llm_messages(question, conversation_history, context)
    response = llm.invoke(messages)
    return response_to_text(response.content)


# ============================================================
# 8. HELPER UI & PENANGANAN ERROR
# ============================================================

def render_sources(sources: list[dict[str, Any]]) -> None:
    """Tampilkan daftar sumber referensi hasil retrieval FAISS."""
    if not sources:
        st.caption(
            "Tidak ada konteks dokumen yang memenuhi ambang relevansi retrieval."
        )
        return

    with st.expander(
        f"Sumber referensi ({len(sources)} ditemukan)",
        icon=":material/menu_book:",
    ):
        for source in sources:
            page_info = (
                f" — Halaman {source['page']}" if source.get("page") is not None else ""
            )
            score_pct = int(round(max(0.0, min(1.0, float(source["score"]))) * 100))
            st.markdown(
                f"**[{source['label']}]** {source['name']}{page_info} "
                f":gray[· relevansi {score_pct}%]"
            )
            if snippet := source.get("snippet"):
                st.caption(snippet)


def reset_conversation() -> None:
    """Bersihkan riwayat percakapan saat ini."""
    st.session_state.messages = []
    st.session_state.pop("retry_last", None)
    st.session_state.chat_session_id = uuid.uuid4().hex


def request_retry() -> None:
    """Tandai agar pertanyaan terakhir dikirim ulang."""
    st.session_state.retry_last = True


# ============================================================
# 9. INISIALISASI SESSION STATE
# ============================================================

st.session_state.setdefault("messages", [])
st.session_state.setdefault("chat_session_id", uuid.uuid4().hex)


# ============================================================
# 10. SIDEBAR
# ============================================================

with st.sidebar:
    st.title("BudayaNusa", icon=":material/museum:")
    st.caption("Asisten virtual edukasi seni dan budaya Nusantara")

    st.button(
        "Percakapan baru",
        icon=":material/edit_square:",
        width="stretch",
        on_click=reset_conversation,
        key="btn_reset_chat",
    )

    kb_status_slot = st.container()

    with st.expander("Tentang & teknologi", icon=":material/info:"):
        st.markdown(
            "BudayaNusa menjawab pertanyaan seputar seni tradisional, wastra, "
            "adat istiadat, Warisan Budaya Takbenda, dan Objek Pemajuan Kebudayaan "
            "berbasis dokumen referensi (RAG)."
        )
        st.caption(
            f"**LLM:** `{GEMINI_MODEL}`  \n"
            f"**Embedding:** MiniLM-L12-v2 (lokal)  \n"
            f"**Vector store:** FAISS  \n"
            f"**Top-K / ambang:** `k={RETRIEVAL_K}`, `≥{RELEVANCE_THRESHOLD:.2f}`"
        )

    st.caption("BudayaNusa · Proyek UAS Sains Data")


# ============================================================
# 11. HEADER APLIKASI
# ============================================================

st.title("BudayaNusa", icon=":material/museum:")
st.caption(
    "Pelajari seni tradisional, wastra, filosofi, adat istiadat, dan "
    "Warisan Budaya Takbenda Indonesia berdasarkan dokumen referensi terpercaya."
)


# ============================================================
# 12. VALIDASI API KEY & INISIALISASI RESOURCE
# ============================================================

if not GOOGLE_API_KEY:
    st.error(
        "Silakan atur `GOOGLE_API_KEY` pada file `.env` atau `.streamlit/secrets.toml`, "
        "lalu jalankan ulang aplikasi.",
        title="Google Gemini API key belum dikonfigurasi",
        icon=":material/key_off:",
    )
    st.stop()

pdf_signature = get_pdf_signature()
if not pdf_signature:
    st.warning(
        "Belum ada dokumen PDF di folder `documents/`. "
        "Tambahkan dokumen referensi lalu muat ulang halaman.",
        title="Dokumen referensi belum tersedia",
        icon=":material/folder_open:",
    )
    st.stop()

try:
    with st.spinner(
        "Menyiapkan model dan knowledge base BudayaNusa "
        "(pemuatan pertama di server dapat memakan waktu beberapa saat)..."
    ):
        llm = initialize_llm(GOOGLE_API_KEY, GEMINI_MODEL)
        vectorstore, total_pages, total_chunks, source_names, loaded_from_disk = (
            load_or_build_vectorstore(
                pdf_signature=pdf_signature,
                embedding_model=EMBEDDING_MODEL,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )
        )
except Exception:
    logging.exception("Gagal menyiapkan model atau knowledge base BudayaNusa")
    st.error(
        "Maaf, layanan belum dapat disiapkan saat ini. Silakan coba lagi nanti.",
        title="Layanan belum siap",
        icon=":material/error:",
    )
    st.stop()

with kb_status_slot:
    st.badge(
        "Knowledge base siap",
        icon=":material/check_circle:",
        color="green",
    )
    st.caption(
        f"{total_pages} halaman · {total_chunks} chunk · "
        f"{'dari cache disk' if loaded_from_disk else 'baru dibangun'}"
    )
    if source_names:
        with st.expander(
            f"Dokumen sumber ({len(source_names)})",
            icon=":material/description:",
        ):
            for doc_name in source_names:
                st.caption(f"• {doc_name}")


# ============================================================
# 13. CHAT INPUT, SARAN, & RETRY
# ============================================================

user_question = st.chat_input(
    "Tanyakan tentang seni, wastra, adat, atau warisan budaya Nusantara...",
    submit_mode="stop",
    max_chars=2000,
    key="chat_input",
)

history: list[dict[str, Any]] = st.session_state.messages
last_unanswered = bool(history) and history[-1].get("role") == "user"
retrying = (
    not user_question
    and last_unanswered
    and st.session_state.pop("retry_last", False)
)

if retrying:
    user_question = str(history[-1]["content"])

suggestion_slot = st.empty()
if not history and not user_question:
    selected_label = suggestion_slot.pills(
        "Contoh pertanyaan",
        list(SUGGESTED_QUESTIONS.keys()),
        label_visibility="collapsed",
        key=f"suggestions_{st.session_state.chat_session_id}",
    )
    if selected_label:
        user_question = SUGGESTED_QUESTIONS[selected_label]
        suggestion_slot.empty()
elif user_question:
    suggestion_slot.empty()


# ============================================================
# 14. TAMPILKAN RIWAYAT PERCAKAPAN
# ============================================================

for msg in history:
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        st.markdown(str(msg.get("content", "")))
        if role == "assistant":
            render_sources(msg.get("sources") or [])

if not user_question and last_unanswered:
    with st.chat_message("assistant"):
        st.caption("Jawaban untuk pertanyaan ini belum selesai diproses.")
        st.button(
            "Coba lagi",
            icon=":material/refresh:",
            type="tertiary",
            on_click=request_retry,
            key=f"retry_{history[-1]['id']}",
        )


# ============================================================
# 15. PROSES PERTANYAAN BARU / RETRY
# ============================================================

if user_question:
    cleaned_question = user_question.strip()
    if not cleaned_question:
        st.stop()

    previous_history = history[:-1] if retrying else list(history)

    if not retrying:
        with st.chat_message("user"):
            st.markdown(cleaned_question)
        history.append(
            {
                "id": uuid.uuid4().hex,
                "role": "user",
                "content": cleaned_question,
            }
        )

    with st.chat_message("assistant"):
        try:
            start_time = time.perf_counter()
            with st.status(
                ":shimmer[Mencari referensi dokumen...]",
                type="compact",
            ) as status:
                retrieval_query = build_retrieval_query(
                    cleaned_question,
                    previous_history,
                )
                context, sources = retrieve_context(
                    query=retrieval_query,
                    vectorstore=vectorstore,
                )
                elapsed_ms = int((time.perf_counter() - start_time) * 1000)
                if sources:
                    status.update(
                        label=f"Ditemukan {len(sources)} referensi relevan ({elapsed_ms} ms)",
                        state="complete",
                    )
                else:
                    status.update(
                        label=f"Tidak ada referensi di atas ambang relevansi ({elapsed_ms} ms)",
                        state="complete",
                    )

            llm_messages = build_llm_messages(
                question=cleaned_question,
                conversation_history=previous_history,
                context=context,
            )

            answer_raw = st.write_stream(
                stream_response(llm, llm_messages),
                cursor=":primary[▍]",
            )
            answer = response_to_text(answer_raw).strip()

            if not answer:
                raise RuntimeError(
                    "Model Gemini tidak mengembalikan teks jawaban. Silakan coba lagi."
                )

            render_sources(sources)

            history.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )

        except Exception:
            logging.exception("Gagal memproses pertanyaan BudayaNusa")
            st.error(
                "Maaf, pertanyaan belum dapat diproses saat ini. Silakan coba lagi.",
                title="Terjadi kendala",
                icon=":material/error:",
            )
            st.button(
                "Coba lagi",
                icon=":material/refresh:",
                type="tertiary",
                on_click=request_retry,
                key=f"retry_inline_{history[-1]['id']}",
            )
