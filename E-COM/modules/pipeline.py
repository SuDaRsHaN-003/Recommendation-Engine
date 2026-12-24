import re
import numpy as np
from typing import List, Optional
from .hybrid import Hybrid_Retrieval
from .techniques import map_reduce, stuff, refine
from .formatter import format_response
from .prompts import recommendation_prompt

DOMAIN_SEEDS = [
    "electronics", "monitor", "speaker", "headphones", "charger", "webcam", "smartwatch"
    "gaming", "laptop", "stand", "accessory", "battery", "resolution", "curved"
]

SEMANTIC_THRESHOLD = 0.65
DOC_SIMILARITY_THRESHOLD = 0.60

class ECom_RAG_Pipeline:
    def __init__(self, llm, retriever: Hybrid_Retrieval, embeddings,
                 semantic_threshold: float = SEMANTIC_THRESHOLD,
                 doc_similarity_threshold: float = DOC_SIMILARITY_THRESHOLD):
        self.llm = llm
        self.retriever = retriever
        self.embeddings = embeddings
        self.semantic_threshold = semantic_threshold
        self.doc_similarity_threshold = doc_similarity_threshold

        self._domain_vector = self._build_domain_vector(DOMAIN_SEEDS)
        keywords = "|".join(re.escape(k) for k in DOMAIN_SEEDS)
        self._keyword_re = re.compile(rf"\b({keywords})\b", flags=re.IGNORECASE)

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _build_domain_vector(self, seeds: List[str]) -> Optional[List[float]]:
        try:
            seed_embs = self.embeddings.embed_documents(seeds)
        except AttributeError:
            seed_embs = [self.embeddings.embed_query(s) for s in seeds]
        if not seed_embs:
            return None
        avg = np.mean(np.array(seed_embs, dtype=float), axis=0)
        return avg.tolist()

    def is_domain_allowed(self, query: str, top_k: int = 3) -> bool:
        q = query.strip().lower()

        if self._keyword_re.search(q):
            return True

        if self._domain_vector is not None:
            try:
                if hasattr(self.embeddings, "embed_query"):
                    q_vec = self.embeddings.embed_query(query)
                else:
                    q_vec = self.embeddings.embed_documents([query])[0]
                sim = self._cosine(q_vec, self._domain_vector)
                if sim >= self.semantic_threshold:
                    return True
            except Exception:
                pass

        try:
            docs = self.retriever.my_invoke(query, top_k=top_k)
            if docs:
                if hasattr(self.embeddings, "embed_query"):
                    q_vec = self.embeddings.embed_query(query)
                    doc_texts = [d.page_content for d in docs]
                    doc_vecs = self.embeddings.embed_documents(doc_texts)
                else:
                    all_embs = self.embeddings.embed_documents([query] + [d.page_content for d in docs])
                    q_vec = all_embs[0]
                    doc_vecs = all_embs[1:]

                for dv in doc_vecs:
                    if self._cosine(q_vec, dv) >= self.doc_similarity_threshold:
                        return True
        except Exception:
            return False

        return False

    def run(self, query: str, mode: str = "stuff", top_k: int = 5):
      
        if not self.is_domain_allowed(query, top_k=top_k):
            return "This query is outside the allowed domain."

        docs = self.retriever.my_invoke(query, top_k=top_k)
        context = "\n".join([doc.page_content for doc in docs])

        prompt = recommendation_prompt(query, context)

        # Run chosen technique
        if mode == "stuff":
            raw_response = stuff(self.llm, prompt, docs)
        elif mode == "map_reduce":
            raw_response = map_reduce(self.llm, prompt, docs)
        elif mode == "refine":
            raw_response = refine(self.llm, prompt, docs)
        else:
            raise ValueError("Mode must be one of: 'stuff', 'map_reduce', 'refine'")

        return format_response(raw_response)