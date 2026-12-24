from rag_strategies.hybrid import Hybrid_Retrieval
from rag_strategies.semantic_guard_pipeline import RAG_Pipeline_v3
from langchain_openai import ChatOpenAI

# Initialize LLM
llm = ChatOpenAI(
    model="qwen3-vl-4b",
    api_key="not needed",  # cannot be empty
    base_url="http://localhost:1234/v1"
)

class DummyEmbeddings:
    def embed_query(self, text):
        return [0.0]  # return a trivial vector
    def embed_documents(self, docs):
        return [[0.0] for _ in docs]


retriever = Hybrid_Retrieval([])
embeddings = DummyEmbeddings()
pipeline = RAG_Pipeline_v3(llm, retriever, embeddings)

print("------------------------------------------------------------------------------------------------------------------------")
print(pipeline.run("Suggest a non-vegan light starter before the main dish", mode="stuff"))
print("------------------------------------------------------------------------------------------------------------------------")
# print(pipeline.run("Tell me about Football", mode="map_reduce"))
# print("------------------------------------------------------------------------------------------------------------------------")
# print(pipeline.run("Explain Cloud Computing", mode="refine"))
# print("------------------------------------------------------------------------------------------------------------------------")