"""
Docstring for rag_strategies.hybrid
The hybrid.py contains the Hybrid_Retrieval file that combines 2 types of retriever
1) Dense_Retriever - Uses Hugging Face Embeddings,Chroma(The default retrieval method)
2) Sparse_Retriever - Uses BM25Retriever
Lastly the CrossEncoder library is used for ranking the results from llm
"""
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from sentence_transformers import CrossEncoder

e_model = "sentence-transformers/all-MiniLM-L6-v2"
re_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

class Hybrid_Retrieval:
    def __init__(self, docs=None, vector_store=None,
                 embedding_model=e_model, rerank_model=re_model):
        """
        Initialize either from raw docs or from a persisted vector store.
        """
        if docs is None and vector_store is None:
            self.vector_store = None
            self.dense_retriever = None
            self.sparse_retriever = None
            self.re_encoder = None
        else:
            embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
            if docs is not None:
                # Build vector store from docs
                self.vector_store = Chroma.from_documents(docs, embeddings)
                self.sparse_retriever = BM25Retriever.from_documents(docs)
            else:
                # Use existing vector store
                self.vector_store = vector_store
                self.sparse_retriever = None  # optional, only if you want BM25

            self.dense_retriever = self.vector_store.as_retriever()
            self.re_encoder = CrossEncoder(rerank_model)

    def my_invoke(self, query, top_k=5, candidate_k=20):
        if self.dense_retriever is None:
            print("No retriever available.")
            return []

        dense_results = self.dense_retriever.invoke(query)
        sparse_results = self.sparse_retriever.invoke(query) if self.sparse_retriever else []

        candidates = (dense_results + sparse_results)[:candidate_k]
        if not candidates:
            return []

        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.re_encoder.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]