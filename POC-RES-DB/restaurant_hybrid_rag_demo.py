# restaurant_hybrid_rag_demo.py

# Built-in Libraries
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI

#Custom Modules
from modules.hybrid import Hybrid_Retrieval
from modules.pipeline import RAG_Pipeline

# Paths to Chroma DBs
vegan_path = os.path.relpath(r"POC-RES-DB\chroma_db_vegan")
all_path   = os.path.relpath(r"POC-RES-DB\chroma_db_all")

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Query classifier
def choose_store(query: str):
    if "vegan" in query.lower():
        return Chroma(embedding_function=embeddings, persist_directory=vegan_path)
    else:
        return Chroma(embedding_function=embeddings, persist_directory=all_path)

# Orchestration pipeline
def run_pipeline(query: str, llm, mode: str = "stuff"):
    # Step 1: Choose correct store
    store = choose_store(query)

    # Step 2: Convert store docs into Hybrid_Retrieval
    docs = store.similarity_search(query, k=20)  # candidate pool
    retriever = Hybrid_Retrieval(docs=docs)

    # Step 3: Wrap with RAG_Pipeline (Domain Guard, thresholds, etc.)
    rag = RAG_Pipeline(llm, retriever, embeddings)

    # Step 4: Run Pipeline with chosen mode
    return rag.run(query, mode=mode, top_k=5)

# LLM Setup (local endpoint)
llm = ChatOpenAI(
    model="qwen3-vl-4b",
    api_key="dummy_key",   # Placeholder
    base_url="http://localhost:1234/v1"
)

# Format The Response Received From LLM.
def format_response(response):
    if hasattr(response,"content"):
        return response.content.strip()
    if isinstance(response,dict) and "content" in response:
        return response['content'].strip()
    return str(response)

if __name__ == "__main__":
    query = "Suggest a vegan starter before a main dish for Dinner."
    response = run_pipeline(query, llm, mode="map_reduce")

    print("________________________________________________________________________________________")
    print("\n LLM RECOMMENDATION : ", format_response(response))
    print("________________________________________________________________________________________")