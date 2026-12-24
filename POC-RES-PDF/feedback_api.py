from flask import Flask,jsonify,request
from psycopg2.extras import RealDictCursor 
import psycopg2 # Library to connect with pgadmin

app = Flask(__name__)

# DB Connection (Postgre SQL)
def get_connection():
    return psycopg2.connect(
        host = "localhost",
        database = "practice",
        user = "postgres",
        password = "susan@123"
    )

@app.route("/feedback",methods =["POST"])
def feedback():
    data = request.json
    USER_ID = data.get("USER_ID")
    QUERY = data.get("QUERY")
    RECOMMENDATION = data.get("RECOMMENDATION")
    RATING = data.get("RATING")
    COMMENT = data.get("COMMENT")

    conn = get_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    cur.execute(
        """INSERT INTO FEEDBACK (USER_ID,QUERY,RECOMMENDATION,RATING,COMMENT)
        VALUES (%s,%s,%s,%s,%s)
        RETURNING ID;""",
        (USER_ID,QUERY,RECOMMENDATION,RATING,COMMENT)
    )
    feedback_id = cur.fetchone()[0]
    conn.commit()
    cur.close()
    conn.close()

    return jsonify({"status":"success","FEEDBACK_ID":feedback_id})