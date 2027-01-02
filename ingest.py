import pickle
from pathlib import Path
import chromadb
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

DATA_DIR = Path("./data")
CHROMA_DIR = Path("./chroma_db")
COLLECTION_NAME = "rag_docs"
NODES_PATH = Path("nodes.pkl")
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Missing data folder: {DATA_DIR.resolve()}")

    # 1. Load documents from ./data
    documents = SimpleDirectoryReader(str(DATA_DIR)).load_data()
    print(f"Loaded {len(documents)} document page(s).")

    # 2. Split into chunks and attach metadata
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)

    for i, node in enumerate(nodes):
        file_name = node.metadata.get("file_name", "unknown")
        page_label = node.metadata.get("page_label", "")
        node.metadata["chunk_id"] = f"chunk_{i}"
        node.metadata["file_name"] = file_name
        node.metadata["page_label"] = page_label

    # 3. Persist nodes for BM25 keyword retrieval
    with NODES_PATH.open("wb") as f:
        pickle.dump(nodes, f)
    print(f"Created {len(nodes)} chunk(s) and saved {NODES_PATH}.")

    # 4. Reset Chroma collection cleanly to avoid duplicates on re-ingest
    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing_names = {c.name for c in db.list_collections()}
    if COLLECTION_NAME in existing_names:
        db.delete_collection(COLLECTION_NAME)
        print(f"Cleared existing Chroma collection '{COLLECTION_NAME}'.")

    collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 5. Embed and index into ChromaDB
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    print(f"Done! Saved embeddings to {CHROMA_DIR} (collection: '{COLLECTION_NAME}').")


if __name__ == "__main__":
    main()
