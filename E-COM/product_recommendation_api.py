from flask import Flask, request, jsonify
from modules import ECom_RAG_Pipeline, Hybrid_Retrieval, format_response
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAI
from langchain_community.vectorstores import Chroma

# Initialize Flask
app = Flask(__name__)

# Initialize embeddings + Chroma DB
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
chroma_db = Chroma(
    embedding_function=embeddings,
    persist_directory="E-COM/chroma_db_LLM"
)

# Initialize Hybrid Retrieval with vector store
retriever = Hybrid_Retrieval(vector_store=chroma_db)

# Initialize LLM
llm = OpenAI(
    model="mistralai/ministral-3-3b",
    api_key="dummy_key_123",
    base_url="http://localhost:1234/v1"
)

# Create pipeline
pipeline = ECom_RAG_Pipeline(llm, retriever, embeddings)

@app.route("/recommend", methods=["POST"])
def recommend():
    """
    API endpoint to get product recommendations.
    write in JSON: { "query": "...", "mode": "stuff/map_reduce/refine" }
    """
    data = request.get_json()
    query = data.get("query", "")
    mode = data.get("mode", "map_reduce")

    if not query:
        return jsonify({"error": "Query is required"}), 400

    try:
        response = pipeline.run(query, mode=mode)
        return jsonify({"recommendation": response})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
@app.route("/check", methods=["GET"])
def check():
    return jsonify({"status": "Service is running"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)