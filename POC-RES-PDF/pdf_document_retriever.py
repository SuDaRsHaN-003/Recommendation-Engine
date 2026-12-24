from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from rag_strategies.hybrid import Hybrid_Retrieval
import os

file = os.path.abspath(r"D:\Vasara\Restaurant-Food-Menu-Sample\Menu.pdf")
def retriever_setup(pdf_path : str = file,chunk_size : int =500,chunk_overlap : int = 50):
    # LOAD PDF
    try:
        file_loader = PyMuPDFLoader(pdf_path)
        docs = file_loader.load()
    except Exception as e:
        raise RuntimeError(f"Failed load the datasource at {pdf_path}:{e}")
    #SPLIT CONTENTS AND GENERATE CHUNKS
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size,chunk_overlap = chunk_overlap)
    chunks = text_splitter.split_documents(docs)
    
    #EMBEDDINGS AND RETRIEVER
    
    retriever = Hybrid_Retrieval(chunks)
    return retriever