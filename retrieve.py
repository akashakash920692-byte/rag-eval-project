import pickle
from pathlib import Path
import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.retrievers import QueryFusionRetriever, VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore
from sentence_transformers import CrossEncoder

# Prevent LlamaIndex from defaulting to OpenAI
Settings.llm = None

CHROMA_DIR = Path("./chroma_db")
COLLECTION_NAME = "rag_docs"
NODES_PATH = Path("nodes.pkl")
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_embed_model = None
_index = None
_nodes = None
_reranker = None


def _get_index() -> VectorStoreIndex:
    global _embed_model, _index
    if _index is None:
        _embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
        db = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = db.get_or_create_collection(COLLECTION_NAME)
        vector_store = ChromaVectorStore(chroma_collection=collection)
        _index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=_embed_model,
        )
    return _index


def _get_nodes():
    global _nodes
    if _nodes is None:
        if not NODES_PATH.exists():
            raise FileNotFoundError("Missing nodes.pkl. Run `python ingest.py` first.")
        with NODES_PATH.open("rb") as f:
            _nodes = pickle.load(f)
    return _nodes


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def get_retriever(mode: str = "hybrid", top_k: int = 10):
    index = _get_index()
    nodes = _get_nodes()

    vector_retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k)
    bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)

    if mode == "dense":
        return vector_retriever
    if mode == "bm25":
        return bm25_retriever
    return QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        similarity_top_k=top_k,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )


def retrieve(query: str, mode: str = "hybrid_rerank", top_n: int = 5):
    if mode == "hybrid_rerank":
        candidates = get_retriever("hybrid", top_k=min(15, max(top_n * 3, 10))).retrieve(query)
        if not candidates:
            return []
        reranker = _get_reranker()
        pairs = [(query, c.node.get_content()) for c in candidates]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_n]]

    return get_retriever(mode, top_k=top_n).retrieve(query)
