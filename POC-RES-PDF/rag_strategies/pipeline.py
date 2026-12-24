"""
Docstring for rag_strategies.pipeline
The RAG_Pipeline class provides us with unified interface where we can choose which technique to be deployed for retrieving the 
answer for the user's query
"""
from .hybrid import Hybrid_Retrieval
from .penalized_answer_strategies import map_reduce,stuff,refine

class RAG_Pipeline:
    def __init__(self,llm,retriever : Hybrid_Retrieval):
        self.llm = llm
        self.retriever = retriever

    def run(self,query : str,mode : str, top_k : int =5):
        docs = self.retriever.my_invoke(query,top_k=top_k)

        if mode == "stuff":
            return stuff(self.llm,query,docs)
        elif mode == "map_reduce":
            return map_reduce(self.llm,query,docs)
        elif mode == "refine":
            return refine(self.llm,query,docs)
        else:
            return ValueError("Choose a valid mode value (stuff, map_reduce, refine)")