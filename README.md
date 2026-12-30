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

---

### 3. Push to GitHub
First, create an empty repo named **`rag-eval-project`** at [github.com/new](https://github.com/new) (don't check README or `.gitignore`). Then run these in your terminal:

```bash
git init
git add .
git commit -m "Initial commit: local Document Q/A RAG app"
git branch -M main
git remote add origin [https://github.com/akashakash920692-byte/rag-eval-project.git](https://github.com/akashakash920692-byte/rag-eval-project.git)
git push -u origin main
