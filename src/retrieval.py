import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, CrossEncoder
from .config import EMBEDDING_MODEL, RERANKER_MODEL

class HybridRetriever:
    """Combines TF-IDF lexical similarity and sentence-transformer semantic similarity."""
    def __init__(self, documents, use_models=True):
        self.documents = documents
        self.filter_log = []
        self.texts = [d["text"] for d in documents]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.sparse = self.vectorizer.fit_transform(self.texts)
        self.encoder = SentenceTransformer(EMBEDDING_MODEL) if use_models else None
        self.dense = self.encoder.encode(self.texts, normalize_embeddings=True) if self.encoder else None

    def search(self, query, top_k=50, filters=None, user_level=1):
        filters = filters or {}
        self.filter_log.append({"query": query, "filters": dict(filters), "user_level": int(user_level)})
        allowed = []
        for i, doc in enumerate(self.documents):
            if int(doc.get("access_level", 0)) > int(user_level):
                continue
            if filters.get("department") and doc.get("department") != filters["department"]:
                continue
            if filters.get("doc_type") and doc.get("doc_type") != filters["doc_type"]:
                continue
            if filters.get("year_gte") and int(doc.get("year", 0)) < int(filters["year_gte"]):
                continue
            if filters.get("confidentiality") and doc.get("confidentiality") != filters["confidentiality"]:
                continue
            allowed.append(i)
        if not allowed:
            return []
        q_sparse = self.vectorizer.transform([query])
        lexical = cosine_similarity(q_sparse, self.sparse[allowed]).ravel()
        if self.encoder:
            q_dense = self.encoder.encode([query], normalize_embeddings=True)[0]
            semantic = np.dot(self.dense[allowed], q_dense)
        else:
            semantic = lexical
        scores = 0.5 * lexical + 0.5 * semantic
        order = np.argsort(scores)[::-1][:top_k]
        return [{"document": self.documents[allowed[j]], "score": float(scores[j])} for j in order]

class Reranker:
    def __init__(self, use_model=True):
        self.model = CrossEncoder(RERANKER_MODEL) if use_model else None

    def rerank(self, query, candidates, top_k=5):
        if not candidates:
            return []
        if self.model:
            pairs = [(query, x["document"]["text"]) for x in candidates]
            scores = self.model.predict(pairs)
        else:
            # Deterministic fallback for tests; not a substitute for cross-encoder evaluation.
            scores = [x["score"] for x in candidates]
        ranked = sorted(
            [dict(item, rerank_score=float(score)) for item, score in zip(candidates, scores)],
            key=lambda x: x["rerank_score"], reverse=True
        )
        return ranked[:top_k]

def benchmark_reranking(query, candidates, reranker):
    results = {}
    for n in (20, 50):
        subset = candidates[:n]
        start = time.perf_counter()
        reranker.rerank(query, subset, top_k=5)
        results[n] = round((time.perf_counter() - start) * 1000, 2)
    return results
