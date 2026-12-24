from modules import ECom_RAG_Pipeline, Hybrid_Retrieval
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAI
from langchain_community.vectorstores import Chroma

#embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#Chroma DB
chroma_db = Chroma(
    embedding_function=embeddings,
    persist_directory="E-COM/chroma_db_LLM"
)

#Hybrid Retrieval with vector store
retriever = Hybrid_Retrieval(vector_store=chroma_db)

#LLM
llm = OpenAI(model="mistralai/ministral-3-3b", api_key="dummy_key_123", base_url="http://localhost:1234/v1")

#Pipeline
pipeline = ECom_RAG_Pipeline(llm, retriever, embeddings)

#Test query
query = "Suggest a curved monitor for gaming purposes."
response = pipeline.run(query, mode="map_reduce")

print("________________________________________________________________________________________")
print(response)
print("________________________________________________________________________________________")