import os
import psycopg2
import pandas as pd

def get_connection():
    return psycopg2.connect(
        host = "localhost",
        database = "practice",
        user = "postgres",
        password = "susan@123"
    )

foods_df = pd.read_csv(os.path.abspath(r"D:\Vasara\Restaurant-Food-Menu-Sample\food.csv"))
ratings_df = pd.read_csv(os.path.abspath(r"D:\Vasara\Restaurant-Food-Menu-Sample\ratings.csv"))

# print(foods_df.head()) Run these lines to check whether pandas is reading the csv files
# print("-------------------------------------------------------------------------------------------")
# print(ratings_df.head())

def insert_foods_df(conn,df):
    cur = conn.cursor()
    for _ , row in df.iterrows():
        cur.execute(
            """INSERT INTO FOODS (FOOD_ID,NAME,C_TYPE,VEG_NON,DESCRIBE)
            VALUES (%s,%s,%s,%s,%s) ON CONFLICT(FOOD_ID) DO NOTHING;""",
            (row['Food_ID'],row['Name'],row['C_Type'],row['Veg_Non'],row['Describe'])
        )
    conn.commit()
    cur.close()



def insert_ratings_df(conn, df):
    cur = conn.cursor()
    for _, row in df.iterrows():
        if pd.isna(row['User_ID']) or pd.isna(row['Food_ID']) or pd.isna(row['Rating']):
            continue
        cur.execute(
            """INSERT INTO RATINGS (USER_ID,FOOD_ID,RATING)
            VALUES (%s,%s,%s) ON CONFLICT (USER_ID,FOOD_ID) DO NOTHING;""",
            (int(row['User_ID']), int(row['Food_ID']), int(row['Rating']))
        )
    conn.commit()
    cur.close()

if __name__ == '__main__':
    conn = get_connection()
    insert_foods_df(conn,foods_df)
    insert_ratings_df(conn,ratings_df)
    conn.close()
    print("Data Transfer Completed, \n Check the Database.")