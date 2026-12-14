
import mysql.connector
from dotenv import load_dotenv
import os

# Load database settings from .env
load_dotenv()

try:
    connection = mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )

    if connection.is_connected():
        print("Successfully connected to MySQL!")

        cursor = connection.cursor()
        cursor.execute("SHOW TABLES")

        print("\nTables in workplace_safety database:")

        for table in cursor.fetchall():
            print(table[0])

        cursor.close()
        connection.close()

except mysql.connector.Error as error:
    print("MySQL connection failed:", error)
