from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
import psycopg2
from decimal import Decimal

def getconnection():
    return psycopg2.connect(
        host='localhost',
        database='practice',
        user='postgres',
        password='susan@123'
    )

def check():
    conn = getconnection()
    cur = conn.cursor()
    cur.execute("SELECT NAME, SLUG, DESCRIPTION, MANUFACTURER, RETAIL_PRICE, CURRENCY, TAGS FROM PRODUCTS;")
    row = cur.fetchone()
    cur.close()
    conn.close()
    return row

def fetch_products():
    conn = getconnection()
    cur = conn.cursor()
    cur.execute("SELECT NAME, SLUG, DESCRIPTION, MANUFACTURER, RETAIL_PRICE, CURRENCY, TAGS FROM PRODUCTS;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def normalize_value(val):
    """Convert complex metadata values into safe types."""
    if isinstance(val, set):
        return list(val)  # or ",".join(val)
    if isinstance(val, Decimal):
        return float(val)
    return str(val)

def convert_to_docs(rows):
    docs = []
    for NAME, SLUG, DESCRIPTION, MANUFACTURER, RETAIL_PRICE, CURRENCY, TAGS in rows:
        text = f"{NAME} : {DESCRIPTION} : {TAGS}"
        metadata = {
            "NAME": normalize_value(NAME),
            "SLUG": normalize_value(SLUG),
            "DESCRIPTION": normalize_value(DESCRIPTION),
            "MANUFACTURER": normalize_value(MANUFACTURER),
            "RETAIL_PRICE": normalize_value(RETAIL_PRICE),
            "CURRENCY": normalize_value(CURRENCY),
            "TAGS": normalize_value(TAGS),
        }
        doc = Document(page_content=text, metadata=metadata)
        docs.append(doc)
    return docs

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
product_docs = convert_to_docs(fetch_products())
product_store = Chroma.from_documents(product_docs, embeddings, persist_directory="./chroma_db_LLM")
product_store.persist()
print("Vector store created and persisted successfully.")