from langchain_openai import OpenAI
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os

# Step 1: Initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Step 2: Connect to Chroma DB (persistent vector store)
chroma_db = Chroma(
    embedding_function=embeddings,
    persist_directory=os.path.relpath(r"E-COM\chroma_db_LLM")
)

# Step 3: Initialize LLM (mocked API key to avoid connection issues)
llm = OpenAI(
    model="mistralai/ministral-3-3b",
    api_key="dummy_key_123",   # random string to bypass API requirement
    base_url="http://localhost:1234/v1"
)

# Step 4: Formatter function (lightweight)
def format_response(raw_response: str) -> str:
    """
    Simply formats the LLM response with indentation and structure.
    """
    return f"\nLLM RECOMMENDATION:\n    {raw_response.strip()}\n"

# Step 5: Main pipeline
def run_pipeline(query: str, llm):
    # Retrieve relevant docs
    retriever = chroma_db.as_retriever(search_kwargs={"k": 3})
    results = retriever.invoke(query)

    # Build context
    context = "\n".join([doc.page_content for doc in results])

    # Ask LLM for reasoning
    prompt = f"""
    You are an e-commerce recommendation assistant.
    Query: {query}

    Retrieved Product Info:
    {context}

    Task:
    - Compare all retrieved products based only on the attributes explicitly listed in their descriptions.
    - Recommend the best product based on the query requirements.
    - Provide the recommendation in the required format.
    """
    raw_response = llm.invoke(prompt)

    if hasattr(raw_response, "content"):
        raw_response = raw_response.content
    elif not isinstance(raw_response, str):
        raw_response = str(raw_response)

    # Format and return
    return format_response(raw_response)


# Step 6: Example query
query = "Suggest a curved monitor for gaming purposes."
response = run_pipeline(query, llm)

print("________________________________________________________________________________________")
print(response)
print("________________________________________________________________________________________")