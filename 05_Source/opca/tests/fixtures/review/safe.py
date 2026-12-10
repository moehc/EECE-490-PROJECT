# The same functions written safely: the review must not report any of them.
import os
import sqlite3

DB_PASSWORD = os.environ["DB_PASSWORD"]


def find_user(conn: sqlite3.Connection, name: str):
    cur = conn.cursor()
    cur.execute("SELECT id, email FROM users WHERE name = ?", (name,))
    return cur.fetchone()


def read_upload(filename: str) -> str:
    base = os.path.realpath("/var/www/uploads")
    path = os.path.realpath(os.path.join(base, filename))
    if not path.startswith(base + os.sep):
        raise ValueError("outside the uploads directory")
    with open(path) as f:
        return f.read()
