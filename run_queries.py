import sqlite3

conn = sqlite3.connect("data/tataplay.db")

with open("sql/queries.sql", "r") as file:
    queries = file.read()

statements = queries.split(";")

for i, query in enumerate(statements, 1):
    if query.strip():
        print(f"\n--- SQL QUERY {i} OUTPUT ---")
        cursor = conn.execute(query)
        rows = cursor.fetchall()

        print("Total rows:", len(rows))

        if i == 3:
            for row in rows[:10]:
                print(row)
            print("Only first 10 rows displayed.")
        else:
            for row in rows:
                print(row)

conn.close()
