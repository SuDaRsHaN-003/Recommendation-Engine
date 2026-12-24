"""
Docstring for rag_strategies.semantic_guard_pipeline
The semantic-guarded version of the keyword-guarded pipeline.
Additional modules used :
1) Regular Expressions
2) Numpy
3) Typing - List,Optional

3-tier domain guard:
1. fast regex keyword match (whole words)
2. semantic similarity using embeddings (query vs domain seed vector)
3. document-overlap fallback (query vs top retrieved chunk similarity)

Initially, The user's Query is moved to Tier-1
The Query will be moved to Tier-2 ,if Tier-1 condition fails
Tier-3 acts as the Fallback Method and runs when both Tier 1&2 fails.

If all 3 tiers doesn't return anything , then the pipeline blocks the user's query from being
transmitted to the LLM.
"""
import re
import numpy as np
from typing import List,Optional
from .hybrid import Hybrid_Retrieval
from .penalized_answer_strategies import map_reduce,stuff,refine

DOMAIN_SEEDS = [
    "restaurant", "menu", "food", "cuisine", "dining",
    "starter", "main", "dessert", "drink", "beverage",
    "dish", "salad", "grill", "seafood", "steak", "sides"
]

# thresholds
SEMANTIC_THRESHOLD = 0.65      # similarity between query and domain vector
DOC_SIMILARITY_THRESHOLD = 0.60  # similarity between query and top retrieved chunk

class RAG_Pipeline_v3:
    def __init__(self, llm, retriever: Hybrid_Retrieval, embeddings, *,
                 semantic_threshold: float = SEMANTIC_THRESHOLD,
                 doc_similarity_threshold: float = DOC_SIMILARITY_THRESHOLD):
        """
        embeddings: object exposes embed_documents(list[str]) -> List[List[float]]
                    and embed_query(str) -> List[float] (or embed_documents can be reused)
        retriever:  Hybrid_Retrieval instance
        """
        self.llm = llm
        self.retriever = retriever
        self.embeddings = embeddings
        self.semantic_threshold = semantic_threshold
        self.doc_similarity_threshold = doc_similarity_threshold

        # precompute domain vector (average of seed embeddings)
        self._domain_vector = self._build_domain_vector(DOMAIN_SEEDS)

        # compile regex for fast path (whole-word, case-insensitive)
        keywords = "|".join(re.escape(k) for k in DOMAIN_SEEDS)
        self._keyword_re = re.compile(rf"\b({keywords})\b", flags=re.IGNORECASE)


    # Utility helpers
    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float: 
        """
        Docstring for _cosine
        convert the vectors(a,b) into array , 
        compare the semantics of the arrays and returns the score
        score range : 0.0 - 1.0 
        1.0 - absolute match
        0.0 - mismatch
        """ 
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _build_domain_vector(self, seeds: List[str]) -> Optional[List[float]]:
        """
        Docstring for _build_domain_vector
        The values present in the DOMAIN_SEEDS are converted into embeddings
        The Average of Embeddings is calculated and returned 
        This provides a single fingerprint semantic to check with instead of multiple strings/embeddings
        """
        try:
            seed_embs = self.embeddings.embed_documents(seeds)
        except AttributeError:
            # some embedding clients use embed_query for single strings; try fallback
            seed_embs = [self.embeddings.embed_query(s) for s in seeds]
        if not seed_embs:
            return None
        avg = np.mean(np.array(seed_embs, dtype=float), axis=0)
        return avg.tolist()

    # Multi-tier domain check

    def is_domain_allowed(self, query: str, top_k: int = 3) -> bool:
        q = query.strip().lower()

        # 1) Fast  keyword match (whole words)
        if self._keyword_re.search(q):
            return True

        # 2) Semantic similarity: query vs domain vector
        if self._domain_vector is not None:
            try:
                # prefer embed_query if available
                if hasattr(self.embeddings, "embed_query"):
                    q_vec = self.embeddings.embed_query(query)
                else:
                    q_vec = self.embeddings.embed_documents([query])[0]
                sim = self._cosine(q_vec, self._domain_vector)
                if sim >= self.semantic_threshold:
                    return True
            except Exception:
                # embedding call failed — fall through to next check
                pass

        # 3) Document-overlap fallback: check similarity to top retrieved chunks
        try:
            docs = self.retriever.my_invoke(query, top_k=top_k)
            if docs:
                # embed the query and the top doc(s)
                if hasattr(self.embeddings, "embed_query"):
                    q_vec = self.embeddings.embed_query(query)
                    doc_texts = [d.page_content for d in docs]
                    doc_vecs = self.embeddings.embed_documents(doc_texts)
                else:
                    # embed_documents accepts list including query first
                    all_embs = self.embeddings.embed_documents([query] + [d.page_content for d in docs])
                    q_vec = all_embs[0]
                    doc_vecs = all_embs[1:]

                # if any top doc is sufficiently similar, allow
                for dv in doc_vecs:
                    if self._cosine(q_vec, dv) >= self.doc_similarity_threshold:
                        return True
        except Exception:
            # retrieval/embedding error — be conservative and block
            return False

        # none of the checks passed
        return False

    # Run method
    
    def run(self, query: str, mode: str = "stuff", top_k: int = 5):
        if not self.is_domain_allowed(query, top_k=top_k):
            return "This query is outside the allowed domain."

        docs = self.retriever.my_invoke(query, top_k=top_k)

        if mode == "stuff":
            return stuff(self.llm, query, docs)
        elif mode == "map_reduce":
            return map_reduce(self.llm, query, docs)
        elif mode == "refine":
            return refine(self.llm, query, docs)
        else:
            raise ValueError("Mode must be one of: 'stuff', 'map_reduce', 'refine'")