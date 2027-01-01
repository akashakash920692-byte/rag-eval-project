import os
import shutil
import time
import chromadb
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
import streamlit as st

st.set_page_config(page_title="RAG Doc Q&A", page_icon="📄")
st.title("📄 Document Q&A (Local RAG)")

CHROMA_PATH = "./chroma_db"
DATA_PATH = "./data"
COLLECTION_NAME = "rag_docs"

SYSTEM_PROMPT = (
    "You are a concise, grounded document assistant. Answer questions strictly "
    "using the retrieved context from the user's PDFs. If the answer is not in "
    "the context, say clearly that you could not find it in the uploaded documents."
)


@st.cache_resource
def init_models():
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )
    Settings.llm = Ollama(
        model="llama3.2",
        request_timeout=300.0,
        additional_kwargs={"num_predict": 200},
    )


@st.cache_resource
def load_chat_engine():
    init_models()
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    memory = ChatMemoryBuffer.from_defaults(token_limit=2048)
    return index.as_chat_engine(
        chat_mode="condense_plus_context",
        memory=memory,
        similarity_top_k=2,
        system_prompt=SYSTEM_PROMPT,
    )


def get_indexed_pdfs():
    if not os.path.exists(CHROMA_PATH):
        return []
    try:
        db = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = db.get_or_create_collection(COLLECTION_NAME)
        data = collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        files = {
            m.get("file_name")
            for m in metadatas
            if isinstance(m, dict) and m.get("file_name")
        }
        return sorted(files)
    except Exception:
        return []


def delete_pdf(filename):
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = db.get_or_create_collection(COLLECTION_NAME)
    collection.delete(where={"file_name": filename})

    local_file = os.path.join(DATA_PATH, filename)
    if os.path.exists(local_file):
        os.remove(local_file)

    load_chat_engine.clear()


def ingest_pdf(uploaded_file):
    init_models()
    os.makedirs(DATA_PATH, exist_ok=True)
    file_path = os.path.join(DATA_PATH, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    documents = SimpleDirectoryReader(input_files=[file_path]).load_data()
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)

    db = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex(nodes, storage_context=storage_context)
    load_chat_engine.clear()
    return len(nodes)


def clear_database():
    load_chat_engine.clear()
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)
    if os.path.exists(DATA_PATH):
        shutil.rmtree(DATA_PATH)


def format_chat_markdown(messages):
    lines = ["# Document Q&A Session", ""]
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"**{role}:** {msg['content']}")
        if "elapsed" in msg:
            lines.append(f"*Response time: {msg['elapsed']:.2f}s*")
        lines.append("")
    return "\n".join(lines)


# --- Sidebar: PDF Upload & Manager ---
with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    indexed_files = get_indexed_pdfs()

    if uploaded_file is not None:
        if uploaded_file.name in indexed_files:
            st.warning(f"`{uploaded_file.name}` is already indexed.")
        if st.button("Add to Knowledge Base"):
            with st.spinner("Indexing PDF..."):
                chunk_count = ingest_pdf(uploaded_file)
            st.success(f"Added {uploaded_file.name} ({chunk_count} chunks)!")
            st.rerun()

    st.divider()
    st.subheader("Indexed PDFs")
    if indexed_files:
        for fname in indexed_files:
            c_name, c_del = st.columns([4, 1])
            with c_name:
                st.markdown(f"`{fname}`")
            with c_del:
                if st.button("✕", key=f"del_{fname}", help=f"Remove {fname}"):
                    delete_pdf(fname)
                    st.rerun()
    else:
        st.caption("No PDFs indexed yet.")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            load_chat_engine().reset()
            st.rerun()
    with col2:
        if st.button("Clear DB", use_container_width=True):
            clear_database()
            st.session_state.messages = []
            st.success("Database cleared.")
            st.rerun()

    if st.session_state.get("messages"):
        st.download_button(
            label="Export Chat (.md)",
            data=format_chat_markdown(st.session_state.messages),
            file_name="rag_chat_export.md",
            mime="text/markdown",
            use_container_width=True,
        )

# --- Main Chat ---
chat_engine = load_chat_engine()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "elapsed" in message:
            st.caption(f"⏱ {message['elapsed']:.2f}s")

selected_prompt = None
if not st.session_state.messages:
    st.caption("Quick start:")
    q_cols = st.columns(3)
    starters = [
        "Summarize this document",
        "What are the key concepts?",
        "List the main takeaways",
    ]
    for col, starter in zip(q_cols, starters):
        with col:
            if st.button(starter, use_container_width=True):
                selected_prompt = starter

user_input = st.chat_input("Ask a question about your PDF...")
prompt = user_input or selected_prompt

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start_time = time.perf_counter()
        streaming_response = chat_engine.stream_chat(prompt)
        response = st.write_stream(streaming_response.response_gen)
        elapsed = time.perf_counter() - start_time
        st.caption(f"⏱ {elapsed:.2f}s")

    st.session_state.messages.append(
        {"role": "assistant", "content": response, "elapsed": elapsed}
    )
