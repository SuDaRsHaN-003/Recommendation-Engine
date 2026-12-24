import os,pandas as pd
import psycopg2

def get_db_connection():
    conn = psycopg2.connect(
        host="localhost",
        database="practice",
        user="postgres",
        password="susan@123"
    )
    return conn

check = pd.read_excel(os.path.relpath(r"E-COM\LLM-TEST.xlsx"))
print(check.head())

def insert_product_data(conn, df):
    cur = conn.cursor()
    for _, row in df.iterrows():
        cur.execute(
            """INSERT INTO PRODUCTS (NAME,SLUG,DESCRIPTION,MANUFACTURER,RETAIL_PRICE,CURRENCY,TAGS)
            VALUES (%s,%s,%s,%s,%s,%s,%s);""",
            (row['name'], row['slug'], row['description'], row['manufacturer'], row['retail_price'], row['currency'], row['tags'])
        )       #name	     slug	    description	      manufacturer	        retail_price	       currency	        tags

    conn.commit()
    cur.close()

if __name__ == '__main__':
    conn = get_db_connection()
    insert_product_data(conn, check)
    conn.close()
    print("Data Transfer Completed, \n Check the Database.")