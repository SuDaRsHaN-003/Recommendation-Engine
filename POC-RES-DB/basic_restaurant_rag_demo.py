from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
import os

vegan_path = os.path.relpath(r"POC-RES-DB\chroma_db_vegan")
all_path = os.path.relpath(r"POC-RES-DB\chroma_db_all")

embeddings=HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

def choose_store(query:str):
    if "vegan" in query.lower():
        return Chroma(embedding_function=embeddings,persist_directory=vegan_path)
    else:
        return Chroma(embedding_function=embeddings,persist_directory=all_path)

def run_pipeline(query:str,llm):
    store = choose_store(query)
    retriever = store.as_retriever(search_kwargs = {"k":5}) #returns number of results, here top 5 results will be returned.
    results = retriever.invoke(query)
    
    context = "\n".join([doc.page_content for doc in results])
    prompt = f"Given Query : {query} \n\n Relevant dishes:\n{context} \n\n Recommend the best option."
    answer = llm.invoke(prompt).content
    return answer

llm = ChatOpenAI(
    model= "qwen3-vl-4b",
    api_key="not necessary, just write some random string to avoid api connection error",
    base_url="http://localhost:1234/v1"
)
query  = "Suggest a vegan starter before a main dish for Dinner."
response = run_pipeline(query,llm)
print("________________________________________________________________________________________")
print("\n LLM RECOMMENDATION : ",response)
print("________________________________________________________________________________________")