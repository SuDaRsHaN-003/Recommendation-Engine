import psycopg2
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from modules.hybrid import Hybrid_Retrieval
from langchain_core.documents import Document
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_connection():
    return psycopg2.connect(
        host = "localhost",
        database = "practice",
        user = "postgres",
        password = "susan@123"
    )

def fetch_veganfoods():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM VEGAN_FOODS;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def fetch_nonveganfoods():
    conn = get_connection()
    cur=conn.cursor()
    cur.execute("SELECT * FROM NON_VEGAN_FOODS;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def embed_foods(rows):
    docs=[]
    for id, meal,f_type,f_name in rows:
        text = f"({f_type},{f_name}):{meal}"
        vector = embeddings.embed_query(text)
        docs.append((id,text,vector)) # double parenthesis to ensure all 3 fields are treated as single field
    return docs

def convert_to_documents(rows):
    docs = []
    for id, meal, f_type,f_name in rows:
        text = f"{f_name} ({f_type}): {meal}"
        docs.append(
            Document(
                page_content=text,
                metadata={"ID": id, "F_NAME": f_name,"F_TYPE": f_type}
            )
        )
    return docs


# def sim_retrieve(query,docs):
#     q_vec = embeddings.embed_query(query)
#     scores = []
#     for food_id,text,vec in docs:
#         score = sum(q_vec[i]*vec[i] for i in range (len(q_vec)))
#         scores.append((food_id,text,score)) # same as embed_foods
#     scores.sort(key=lambda x : x[2],reverse=True)
#     return scores[:3]

llm = ChatOpenAI(
    model="qwen3-vl-4b",
    api_key="not needed",
    base_url="http://localhost:1234/v1"
)


def format_response(response):
    if hasattr(response,"content"):
        return response.content.strip()
    if isinstance(response,dict) and "content" in response:
        return response['content'].strip()
    return str(response)

fetch_map ={
    "vegan" : fetch_veganfoods(),
    "all" : fetch_nonveganfoods()
}

def rows_assign(query:str):
    query_low = query.lower()

    for key,func in fetch_map.items():
        if key in query_low:
            return func
    return fetch_nonveganfoods()
  
query = "State all fried rice variants available."

rows = rows_assign(query)   # load all dishes from DB
docs = convert_to_documents(rows)        # convert to Document objects
retriever = Hybrid_Retrieval(docs)


results = retriever.my_invoke(query)

context = "\n".join([doc.page_content for doc in results])
prompt = f"User query: {query}\n\nRelevant dishes:\n{context}\n\nRecommend the best option."
answer = llm.invoke(prompt)

cleaned_answer = format_response(answer)
print("LLM Recommendation:\n", cleaned_answer)