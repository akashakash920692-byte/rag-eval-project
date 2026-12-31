import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# 1. Connect to your saved ChromaDB
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection("rag_docs")
vector_store = ChromaVectorStore(chroma_collection=collection)

# 2. Load the same embedding model used in ingest.py
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# 3. Reload the index (no LLM needed just to test retrieval)
index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store,
    embed_model=embed_model,
)

# 4. Ask a test question and print the top matching chunks
retriever = index.as_retriever(similarity_top_k=2)
question = "What are variables in Python?"
results = retriever.retrieve(question)

for i, node in enumerate(results, 1):
    score = f"{node.score:.4f}" if node.score is not None else "N/A"
    print(f"\n--- Result {i} (score: {score}) ---")
    print(node.node.get_text()[:400])
