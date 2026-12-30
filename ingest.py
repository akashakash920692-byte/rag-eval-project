import chromadb
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# 1. Load your PDF(s) from the ./data folder
documents = SimpleDirectoryReader("./data").load_data()
print(f"Loaded {len(documents)} document page(s).")

# 2. Split text into chunks
splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
nodes = splitter.get_nodes_from_documents(documents)
print(f"Created {len(nodes)} chunk(s).")

# 3. Set up local ChromaDB storage
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection("rag_docs")
vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 4. Use a local HuggingFace embedding model
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# 5. Build and save the index
index = VectorStoreIndex(
    nodes,
    storage_context=storage_context,
    embed_model=embed_model,
)

print("Done! Saved embeddings to ./chroma_db")
