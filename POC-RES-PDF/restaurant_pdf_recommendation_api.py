"""
Docstring for POC-RES.app
This is the API version of the POC and built by utilizing the Flask framework which is like Python's Spring Boot
All the necessary modules from the other files are imported here as packages and functions as a single application.
"""
from flask import Flask,request,jsonify
from langchain_openai import ChatOpenAI
from rag_strategies.hybrid import Hybrid_Retrieval
from rag_strategies.semantic_guard_pipeline import RAG_Pipeline_v3
from rag_strategies.penalized_answer_strategies import map_reduce,stuff,refine
from embedding_provider import get_embeddings
from pdf_document_retriever import retriever_setup
from psycopg2.extras import RealDictCursor 
import psycopg2
import logging

#App Initialization
app = Flask(__name__)

# Pipeline & LLM Connection
embeddings = get_embeddings()
retriever=retriever_setup()

llm = ChatOpenAI(
    model="qwen3-vl-4b",
    api_key="not needed", # cannot be empty
    base_url= "http://localhost:1234/v1"
)
pipeline = RAG_Pipeline_v3(llm,retriever,embeddings)

#Logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

# API ENDPOINTS
@app.route("/query",methods=["POST"])
def query():
    data = request.get_json()
    query = data.get("query")
    mode = data.get("mode","stuff")
    top_k = int(data.get("top_k",5))

    logging.info(f"Query Received : {query}, Mode : {mode}, Top_k : {top_k}") #Check this in the console.
    try:
        answer = pipeline.run(query,mode=mode,top_k=top_k)
        return jsonify({"query":query,"answer":answer})
    except Exception as e:
        return jsonify({"Error":str(e)}),500

#Test Route to check connection
@app.route("/check",methods=["GET"])
def check():
    return jsonify({"status":"ok","message":"The App is connected to the Pipeline"})

# DB Connection (Postgre SQL)
def get_connection():
    return psycopg2.connect(
        host = "localhost",
        database = "practice",
        user = "postgres",
        password = "susan@123"
    )

@app.route("/feedback",methods =["POST"])
def feedback():
    data = request.json
    USER_ID = data.get("USER_ID")
    QUERY = data.get("QUERY")
    RECOMMENDATION = data.get("RECOMMENDATION")
    RATING = data.get("RATING")
    COMMENT = data.get("COMMENT")

    logging.info(f"Feedback Received,\n USER_ID : {USER_ID},\n QUERY : {QUERY},\n RECOMMENDATION : {RECOMMENDATION},\n RATING : {RATING},\n COMMENT : {COMMENT}")

    conn = get_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    cur.execute(
        """INSERT INTO FEEDBACK (USER_ID,QUERY,RECOMMENDATION,RATING,COMMENT)
        VALUES (%s,%s,%s,%s,%s)
        RETURNING ID;""",
        (USER_ID,QUERY,RECOMMENDATION,RATING,COMMENT)
    )
    feedback_id = cur.fetchone()["id"]
    conn.commit()
    cur.close()
    conn.close()

    return jsonify({"status":"success","FEEDBACK_ID":feedback_id})

if __name__ == '__main__':
    app.run(host="0.0.0.0",port=5000,debug=True)