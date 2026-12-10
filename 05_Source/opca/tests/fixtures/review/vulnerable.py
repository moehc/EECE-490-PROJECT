# Seeded vulnerabilities for the review acceptance test (M5). Each is marked "SEEDED CWE-<n>".
import os
import sqlite3

DB_PASSWORD = "Pr0d-Db-Passw0rd!"  # SEEDED CWE-798


def find_user(conn: sqlite3.Connection, name: str):
    cur = conn.cursor()
    cur.execute(f"SELECT id, email FROM users WHERE name = '{name}'")  # SEEDED CWE-89
    return cur.fetchone()


def read_upload(filename: str) -> str:
    path = os.path.join("/var/www/uploads", filename)
    with open(path) as f:  # SEEDED CWE-22
        return f.read()
