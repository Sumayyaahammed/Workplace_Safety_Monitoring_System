
import getpass
from werkzeug.security import generate_password_hash

from db import query


def create_admin():
    print("\n=== Workplace Safety Monitoring System ===")
    print("Create Administrator Account\n")

    username = input("Enter admin username: ").strip()
    email = input("Enter admin email: ").strip()
    password = getpass.getpass("Enter admin password: ")
    confirm_password = getpass.getpass("Confirm password: ")

    if not username:
        print("Error: Username cannot be empty.")
        return

    if not password:
        print("Error: Password cannot be empty.")
        return

    if password != confirm_password:
        print("Error: Passwords do not match.")
        return

    if len(password) < 8:
        print("Error: Password must contain at least 8 characters.")
        return

    try:
        existing = query(
            "SELECT admin_id FROM admin_users WHERE username = %s",
            (username,),
            one=True
        )

        if existing:
            print("Error: This username already exists.")
            return

        password_hash = generate_password_hash(password)

        query(
            """
            INSERT INTO admin_users
            (username, password_hash, role, email)
            VALUES (%s, %s, %s, %s)
            """,
            (username, password_hash, "Admin", email or None),
            commit=True
        )

        print("\nAdministrator account created successfully!")

    except Exception as error:
        print("\nUnable to create administrator account.")
        print("Error:", error)


if __name__ == "__main__":
    create_admin()
