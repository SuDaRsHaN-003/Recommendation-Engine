"""
Docstring for rag_strategies.keyword_guard_pipeline
This is the keyword-guarded version of pipeline.py,
domain guard - Ensures that the LLM answers the queries that comes under the specified domain
The domain guard is too strict and restricts the LLM from answering some relevant queries.
"""

from .hybrid import Hybrid_Retrieval
# from .techniques import map_reduce,stuff,refine
from .penalized_answer_strategies import map_reduce,stuff,refine
ALLOWED_DOMAINS=[
        "restaurants","dining","food","soup","ingredients",
        "starter","main","drink","dish"
    ]

class RAG_Pipeline_v2:
    
    def __init__(self,llm,retriever : Hybrid_Retrieval):
        self.llm = llm
        self.retriever = retriever
        
    def is_domain_allowed(self,query : str) -> bool:
        
        return any(domain in query.lower() for domain in ALLOWED_DOMAINS)
    
    def run(self,query : str,mode : str ="stuff",top_k: int=5):
        if not self.is_domain_allowed(query):
            return "Please write a Query within the applied domain...."

        docs = self.retriever.my_invoke(query,top_k=top_k)

        if mode == "stuff":
            return stuff(self.llm,query,docs)
        elif mode == "map_reduce":
            return map_reduce(self.llm,query,docs)
        elif mode =="refine":
            return refine(self.llm,query,docs)
        else:
            raise ValueError("Mode must be either stuff or map_reduce or refine")
    
    