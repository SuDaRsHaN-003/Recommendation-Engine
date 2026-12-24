# For the libraries to be imported the main file should be placed in the outer directory nearby to library folder

import os
from rag_strategies.hybrid import Hybrid_Retrieval
from rag_strategies.semantic_guard_pipeline import RAG_Pipeline_v3
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

llm = ChatOpenAI(
    model = "qwen3-vl-4b",
    api_key= "not needed", # cannot be empty
    base_url="http://localhost:1234/v1"
)

file = os.path.abspath(r"D:\Vasara\Restaurant-Food-Menu-Sample\Menu.pdf")
file_loader = PyMuPDFLoader(file)
docs = file_loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500,chunk_overlap = 50)
chunks = text_splitter.split_documents(docs)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

retriever = Hybrid_Retrieval(chunks)

pipeline = RAG_Pipeline_v3(llm, retriever,embeddings)

print("------------------------------------------------------------------------------------------------------------------------")
print(pipeline.run("Suggest a light starter before the main dish", mode="stuff"))
print("------------------------------------------------------------------------------------------------------------------------")
print(pipeline.run("Tell me about Football", mode="map_reduce"))
print("------------------------------------------------------------------------------------------------------------------------")
print(pipeline.run("Explain Cloud Computing", mode="refine"))
print("------------------------------------------------------------------------------------------------------------------------")

# Explain Cloud Computing , Tell me about Football, List All the starters on the menu.
#"D:\Notes\CC\CC_Unit 1.pdf"
#List All the starters on the menu, no need to explain each one just state the names.