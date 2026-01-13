import os
import numpy as np
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

try:
    import faiss  # pip install faiss-cpu
except Exception:
    faiss = None

from pypdf import PdfReader  # pip install pypdf
from groq import Groq        # pip install groq
from sentence_transformers import SentenceTransformer  # pip install sentence-transformers


# -------------------------
# Utilities
# -------------------------
def ensure_faiss_available():
    if faiss is None:
        raise RuntimeError("faiss is not installed. Install with: pip install faiss-cpu")


def read_file(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        return read_pdf(file)
    elif name.endswith(".txt") or name.endswith(".md"):
        return read_txt(file)
    else:
        raise ValueError(f"Unsupported file type: {name}")


def read_pdf(file):
    reader = PdfReader(file)
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)


def read_txt(file):
    b = file.read()
    try:
        return b.decode("utf-8")
    except Exception:
        return b.decode("latin-1", errors="ignore")


def clean_text(s: str):
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    text = clean_text(text)
    if not text:
        return []
    step = max(1, chunk_size - overlap)
    chunks = []
    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        if chunk.strip():
            chunks.append(chunk.strip())
    return chunks


@st.cache_resource(show_spinner=False)
def load_embedder(model_name: str = "all-MiniLM-L6-v2"):
    # This downloads the model the first time; cached afterward.
    return SentenceTransformer(model_name)


def embed_texts(embedder: SentenceTransformer, texts: list[str], batch_size: int = 64, progress=None) -> np.ndarray:
    if not texts:
        return np.zeros((0, embedder.get_sentence_embedding_dimension()), dtype=np.float32)
    total = len(texts)
    out = []
    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        vecs = embedder.encode(
            batch,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,  # L2-normalized for cosine/IP
        )
        out.append(vecs.astype(np.float32))
        if progress:
            progress.progress(min(1.0, (i + len(batch)) / total))
    return np.vstack(out)


def get_groq_client(api_key: str | None = None):
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GROQ API key. Set GROQ_API_KEY env var or enter it in the sidebar.")
    return Groq(api_key=api_key)


# -------------------------
# Streamlit App
# -------------------------
st.set_page_config(page_title="RAG Chatbot (Groq)", page_icon="⚡", layout="wide")
st.title("⚡ RAG Chatbot — Groq + FAISS + Local Embeddings")

with st.sidebar:
    st.header("Settings")
    groq_api_key = st.text_input("GROQ API Key", type="password", placeholder="gsk_...", help="Or set GROQ_API_KEY env var")

    # Groq chat models (you can change this to any supported model)
    gen_model = st.text_input(
        "Groq model",
        value="llama-3.3-70b-versatile",
        help="Examples: llama3-70b-8192, llama3-8b-8192, mixtral-8x7b-32768, gemma2-9b-it"
    )

    # Local embedding model (SentenceTransformers)
    emb_model = st.text_input(
        "Embedding model (SentenceTransformers)",
        value="all-MiniLM-L6-v2",
        help="e.g., all-MiniLM-L6-v2 (fast), all-mpnet-base-v2 (higher quality)"
    )

    temperature = st.slider("Temperature", 0.0, 1.5, 0.2, 0.05)
    max_tokens = st.slider("Max output tokens", 128, 4096, 512, 64)
    top_k = st.slider("Top-k retrieved chunks", 1, 10, 4, 1)
    chunk_size = st.slider("Chunk size (chars)", 300, 2000, 1000, 50)
    chunk_overlap = st.slider("Chunk overlap (chars)", 0, 400, 200, 10)

    st.divider()
    uploaded_files = st.file_uploader("Upload documents (PDF/TXT/MD)", type=["pdf", "txt", "md"], accept_multiple_files=True)

    col1, col2 = st.columns(2)
    with col1:
        reset_index_btn = st.button("Reset index", use_container_width=True, type="secondary")
    with col2:
        clear_chat_btn = st.button("Clear chat", use_container_width=True, type="secondary")

# Session state
if "rag" not in st.session_state:
    st.session_state.rag = {
        "index": None,
        "dim": None,
        "texts": [],
        "metas": [],
    }
if "history" not in st.session_state:
    st.session_state.history = []

if reset_index_btn:
    st.session_state.rag = {"index": None, "dim": None, "texts": [], "metas": []}
    st.success("Vector index reset.")

if clear_chat_btn:
    st.session_state.history = []
    st.success("Chat cleared.")

# Build / update index
def add_documents_to_index(files):
    if not files:
        return
    ensure_faiss_available()

    # Load embedder once (cached)
    with st.spinner(f"Loading embedder: {emb_model}"):
        embedder = load_embedder(emb_model)

    all_chunks, all_metas = [], []
    with st.spinner("Reading and chunking documents..."):
        for f in files:
            try:
                text = read_file(f)
            except Exception as e:
                st.warning(f"Skipping {f.name}: {e}")
                continue
            chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
            for i, ch in enumerate(chunks):
                all_chunks.append(ch)
                all_metas.append({"source": f.name, "chunk_id": i})

    if not all_chunks:
        st.info("No content extracted from the uploaded files.")
        return

    st.write(f"Preparing {len(all_chunks)} chunks for embedding...")
    prog = st.progress(0.0)
    embeds = embed_texts(embedder, all_chunks, progress=prog)
    prog.progress(1.0)

    # FAISS with inner product (cosine) since vectors are normalized
    if st.session_state.rag["index"] is None:
        dim = embeds.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeds)
        st.session_state.rag.update({
            "index": index,
            "dim": dim,
            "texts": list(all_chunks),
            "metas": list(all_metas),
        })
    else:
        if st.session_state.rag["dim"] != embeds.shape[1]:
            st.error("Embedding dimension mismatch. Reset index or keep the same embedding model.")
            return
        st.session_state.rag["index"].add(embeds)
        st.session_state.rag["texts"].extend(all_chunks)
        st.session_state.rag["metas"].extend(all_metas)

    st.success(f"Added {len(all_chunks)} chunks to the index from {len(files)} file(s).")

if uploaded_files:
    if st.button("Process uploaded files", type="primary"):
        add_documents_to_index(uploaded_files)

# Chat history render
chat_container = st.container()
with chat_container:
    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            if "sources" in msg:
                st.markdown(msg["content"])
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"- {s}")
            else:
                st.markdown(msg["content"])

user_input = st.chat_input("Ask a question about your documents...")
if user_input:
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    if st.session_state.rag["index"] is None or len(st.session_state.rag["texts"]) == 0:
        answer_text = "No index found. Please upload and process documents first."
        st.session_state.history.append({"role": "assistant", "content": answer_text})
        with st.chat_message("assistant"):
            st.markdown(answer_text)
    else:
        try:
            client = get_groq_client(groq_api_key)

            # Embed query
            embedder = load_embedder(emb_model)
            q_vec = embed_texts(embedder, [user_input])

            # Search
            D, I = st.session_state.rag["index"].search(q_vec, k=top_k)
            idxs = I[0].tolist()
            scores = D[0].tolist()

            retrieved = []
            used_sources = []
            for rank, (idx, score) in enumerate(zip(idxs, scores), start=1):
                if idx < 0:
                    continue
                chunk = st.session_state.rag["texts"][idx]
                meta = st.session_state.rag["metas"][idx]
                label = f"{meta['source']}#chunk{meta['chunk_id']} (score={score:.3f})"
                retrieved.append((rank, chunk, meta, label))
                used_sources.append(label)

            # Build prompt with citations
            context_blocks = []
            for rank, chunk, meta, _ in retrieved:
                context_blocks.append(f"[S{rank}] Source: {meta['source']} | Chunk {meta['chunk_id']}\n{chunk}")

            system_prompt = (
                "You are a helpful RAG assistant. Use ONLY the provided context snippets to answer. "
                "If the answer is not in the context, say you don't know. "
                "Cite snippets inline like [S1], [S2] when applicable."
            )
            user_prompt = f"User question:\n{user_input}\n\nContext:\n" + "\n\n".join(context_blocks)

            # Generate
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    resp = client.chat.completions.create(
                        model=gen_model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            *[m for m in st.session_state.history if m["role"] in ("user", "assistant")][-6:],
                            {"role": "user", "content": user_prompt},
                        ],
                    )
                    answer_text = (resp.choices[0].message.content or "").strip()

                st.markdown(answer_text)
                with st.expander("Sources"):
                    for s in used_sources:
                        st.markdown(f"- {s}")

            st.session_state.history.append({
                "role": "assistant",
                "content": answer_text,
                "sources": used_sources
            })

        except Exception as e:
            err = f"Error: {e}"
            st.session_state.history.append({"role": "assistant", "content": err})
            with st.chat_message("assistant"):
                st.markdown(err)