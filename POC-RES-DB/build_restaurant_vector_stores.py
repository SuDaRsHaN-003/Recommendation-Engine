from langchain_community.vectorstores import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
import psycopg2

def getconnection():
    return psycopg2.connect(
        host = 'localhost',
        database = 'practice',
        user = 'postgres',
        password = 'susan@123'
    )

def fetch_veganfoods():
    conn = getconnection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM VEGAN_FOODS;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def fetch_foods():
    conn = getconnection()
    cur=conn.cursor()
    cur.execute("SELECT * FROM ALL_FOODS;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def convert_to_docs(rows):
    docs=[]
    for ID,MEAL,F_TYPE,F_NAME in rows:
        text = f"{F_NAME} ({F_TYPE}) : {MEAL}"
        docs.append(
            Document(
            page_content = text,
            metadata = {"ID" : ID,"F_TYPE" : F_TYPE,"F_NAME" : F_NAME}
        )
    )
    return docs

embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# Vegan-only store
vegan_docs = convert_to_docs(fetch_veganfoods())
vegan_store = Chroma.from_documents(vegan_docs, embeddings, persist_directory="./chroma_db_vegan")
vegan_store.persist()

# Full menu store
all_docs = convert_to_docs(fetch_foods())
all_store = Chroma.from_documents(all_docs, embeddings, persist_directory="./chroma_db_all")
all_store.persist()