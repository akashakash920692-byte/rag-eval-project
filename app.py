import os
import chromadb
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.gemini import Gemini
from llama_index.vector_stores.chroma import ChromaVectorStore
import streamlit as st

st.set_page_config(page_title="Document Q/A", page_icon="📄")
st.title("📄 Document Q/A")


@st.cache_resource
def init_models():
    api_key = st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("Missing GOOGLE_API_KEY in Streamlit secrets.")
        st.stop()

    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )
    Settings.llm = Gemini(model="models/gemini-2.5-flash", api_key=api_key)


@st.cache_resource
def load_query_engine():
    init_models()
    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_or_create_collection("rag_docs")
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    return index.as_query_engine(similarity_top_k=2, streaming=True)


def ingest_pdf(uploaded_file):
    init_models()
    os.makedirs("./data", exist_ok=True)
    file_path = os.path.join("./data", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    documents = SimpleDirectoryReader(input_files=[file_path]).load_data()
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)

    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_or_create_collection("rag_docs")
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex(nodes, storage_context=storage_context)
    load_query_engine.clear()
    return len(nodes)


# --- Sidebar: PDF Upload ---
with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file is not None:
        if st.button("Add to Knowledge Base"):
            with st.spinner("Indexing PDF..."):
                chunk_count = ingest_pdf(uploaded_file)
            st.success(f"Added {uploaded_file.name} ({chunk_count} chunks)!")

# --- Main Chat ---
query_engine = load_query_engine()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        streaming_response = query_engine.query(prompt)
        response = st.write_stream(streaming_response.response_gen)

    st.session_state.messages.append({"role": "assistant", "content": response})
