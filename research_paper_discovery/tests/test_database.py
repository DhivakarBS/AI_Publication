from database.connection import get_connection

try:
    conn = get_connection()

    print("Database connection successful!")

    with conn.cursor() as cursor:
        cursor.execute("SELECT version();")
        print(cursor.fetchone()[0])

        cursor.execute("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
            ORDER BY table_name;
        """)

        print("\nAvailable tables:")
        for row in cursor.fetchall():
            print("-", row[0])

    conn.close()

except Exception as error:
    print("Database connection failed:", error)