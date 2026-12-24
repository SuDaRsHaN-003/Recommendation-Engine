# app.py
# Built-in Libraries
from flask import Flask, request, jsonify
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os

#Custom modules
from modules.hybrid import Hybrid_Retrieval
from modules.pipeline import RAG_Pipeline

app = Flask(__name__)

# Paths to  Chroma DBs
vegan_path = os.path.relpath(r"POC-RES-DB\chroma_db_vegan")
all_path   = os.path.relpath(r"POC-RES-DB\chroma_db_all")

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# LLM setup (local endpoint)
llm = ChatOpenAI(
    model="qwen3-vl-4b",
    api_key="dummy_key",   # placeholder
    base_url="http://localhost:1234/v1"
)

def choose_store(query: str):
    if "vegan" in query.lower():
        return Chroma(embedding_function=embeddings, persist_directory=vegan_path)
    else:
        return Chroma(embedding_function=embeddings, persist_directory=all_path)

def run_pipeline(query: str, mode: str = "stuff"):
    store = choose_store(query)
    docs = store.similarity_search(query, k=20)  # candidate pool
    retriever = Hybrid_Retrieval(docs=docs)
    rag = RAG_Pipeline(llm, retriever, embeddings)
    return rag.run(query, mode=mode, top_k=5)

def format_response(response):
    if hasattr(response,"content"):
        return response.content.strip()
    if isinstance(response,dict) and "content" in response:
        return response['content'].strip()
    return str(response)

@app.route("/query", methods=["POST"])
def query_pipeline():
    data = request.json
    query = data.get("query", "")
    mode = data.get("mode", "stuff")
    if not query:
        return jsonify({"error": "No query provided"}), 400
    response = run_pipeline(query, mode=mode)
    return jsonify({"query": query, "response": format_response(response)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)