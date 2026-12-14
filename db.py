
import os
import mysql.connector
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def get_connection():
    """Create and return a MySQL database connection."""

    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "workplace_safety"),
        connection_timeout=10
    )


def query(sql, params=(), one=False, commit=False):
    """
    Execute a parameterized SQL query.

    one=True    : Return one record.
    commit=True : Commit INSERT, UPDATE or DELETE.
    """

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute(sql, params)

        if commit:
            connection.commit()
            return cursor.lastrowid

        if cursor.with_rows:
            rows = cursor.fetchall()

            if one:
                return rows[0] if rows else None

            return rows

        return None

    except mysql.connector.Error:
        if connection and connection.is_connected():
            connection.rollback()
        raise

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


def delete_violation_and_alerts(violation_id):
    """Delete one violation and its linked alerts in one transaction."""

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute(
            "SELECT violation_id FROM violations WHERE violation_id = %s",
            (violation_id,),
        )
        if cursor.fetchone() is None:
            connection.rollback()
            return False

        cursor.execute(
            "DELETE FROM alerts WHERE violation_id = %s",
            (violation_id,),
        )
        cursor.execute(
            "DELETE FROM violations WHERE violation_id = %s",
            (violation_id,),
        )
        deleted = cursor.rowcount == 1
        connection.commit()
        return deleted

    except mysql.connector.Error:
        if connection and connection.is_connected():
            connection.rollback()
        raise

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()
