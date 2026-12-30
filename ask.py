import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

# 1. Use your same local embedding model + your local Ollama LLM
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = Ollama(model="llama3.2", request_timeout=120.0)

# 2. Load the saved ChromaDB index
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection("rag_docs")
vector_store = ChromaVectorStore(chroma_collection=collection)
index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

# 3. Ask a question and get a full answer grounded in your PDF
query_engine = index.as_query_engine(similarity_top_k=3)

print("Ready! Type 'exit' to quit.")
while True:
  question = input("\nAsk a question: ")
  if question.strip().lower() in {"exit", "quit"}:
    break
  response = query_engine.query(question)
  print("\nAnswer:\n", response)
