# Document Q/A (Local RAG)

A local Retrieval-Augmented Generation (RAG) web app built with LlamaIndex, ChromaDB, HuggingFace embeddings, Ollama, and Streamlit.

## Features
- Upload PDFs directly from the Streamlit sidebar
- Local vector storage with ChromaDB (`./chroma_db`)
- Local embeddings using `BAAI/bge-small-en-v1.5`
- Local LLM inference via Ollama (`llama3.2`)

## Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```
