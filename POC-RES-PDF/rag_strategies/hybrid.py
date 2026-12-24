"""
Docstring for rag_strategies.hybrid
The hybrid.py contains the Hybrid_Retrieval file that combines 2 types of retriever
1) Dense_Retriever - Uses Hugging Face Embeddings,Chroma(The default retrieval method)
2) Sparse_Retriever - Uses BM25Retriever
Lastly the CrossEncoder library is used for ranking the results from llm
"""
# from langchain_community.retrievers import BM25Retriever
# from langchain_huggingface.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma
# from sentence_transformers import CrossEncoder

# e_model = "sentence-transformers/all-MiniLM-L6-v2"
# re_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# class Hybrid_Retrieval:
#     def __init__(self,docs,embedding_model = e_model,rerank_model = re_model):
#         embeddings = HuggingFaceEmbeddings(model_name = embedding_model)
#         self.vector_store = Chroma.from_documents(docs,embeddings)
#         self.dense_retriever = self.vector_store.as_retriever()

#         self.sparse_retriever = BM25Retriever.from_documents(docs)
#         self.re_encoder = CrossEncoder(rerank_model)
    
#     def my_invoke(self,query,top_k=5,candidate_k=20):
#         dense_results = self.dense_retriever.invoke(query)
#         sparse_results = self.sparse_retriever.invoke(query)
#         candidates = (dense_results + sparse_results)[:candidate_k]
#         pairs = [(query,doc.page_content) for doc in candidates]
#         scores = self.re_encoder.predict(pairs)
#         ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
#         return [doc for doc , _ in ranked[:top_k]]
# ------------------------------------------------------------------------------------------
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from sentence_transformers import CrossEncoder

e_model = "sentence-transformers/all-MiniLM-L6-v2"
re_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

class Hybrid_Retrieval:
    def __init__(self, docs=None, embedding_model=e_model, rerank_model=re_model):
        # If docs is None or empty, skip retriever initialization
        if docs is None or len(docs) == 0:
            self.vector_store = None
            self.dense_retriever = None
            self.sparse_retriever = None
            self.re_encoder = None
        else:
            embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
            self.vector_store = Chroma.from_documents(docs, embeddings)
            self.dense_retriever = self.vector_store.as_retriever()
            self.sparse_retriever = BM25Retriever.from_documents(docs)
            self.re_encoder = CrossEncoder(rerank_model)

    def my_invoke(self, query, top_k=5, candidate_k=20):
        # Case 1: No docs available
        if self.dense_retriever is None or self.sparse_retriever is None:
            print("No source documents available. Answering from general knowledge.")
            return []

        # Case 2: Docs available
        elif self.dense_retriever and self.sparse_retriever:
            dense_results = self.dense_retriever.invoke(query)
            sparse_results = self.sparse_retriever.invoke(query)

            # Use candidate_k to limit combined results before reranking
            candidates = (dense_results + sparse_results)[:candidate_k]

            pairs = [(query, doc.page_content) for doc in candidates]
            scores = self.re_encoder.predict(pairs)
            ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
            return [doc for doc, _ in ranked[:top_k]]