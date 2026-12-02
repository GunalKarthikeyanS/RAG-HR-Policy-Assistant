"""Settings in one place. Override any of them with environment variables."""
import os

LLM_MODEL = os.getenv("HR_RAG_LLM", "llama3.2")             # writes the answers
EMBED_MODEL = os.getenv("HR_RAG_EMBED", "nomic-embed-text")  # turns text into vectors
RERANK_MODEL = os.getenv("HR_RAG_RERANKER", "BAAI/bge-reranker-base")
FAST_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # ~20x smaller, for the speed comparison
NLI_MODEL = os.getenv("HR_RAG_NLI", "cross-encoder/nli-deberta-v3-base")

# 0 = run Ollama on the CPU only (this laptop's AMD GPU produces garbage output)
NUM_GPU = int(os.getenv("HR_RAG_NUM_GPU", "0"))

CHUNK_WORDS = 220        # max words per chunk
CANDIDATES = 20          # passages each search method returns before fusion
TOP_K = 4                # passages the LLM reads after reranking
SUPPORT_THRESHOLD = 0.5  # NLI entailment probability needed for a sentence to count as supported

INDEX_DIR = os.getenv("HR_RAG_INDEX_DIR", ".index")
