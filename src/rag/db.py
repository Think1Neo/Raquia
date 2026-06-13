"""
db.py — Conexión a PostgreSQL (pgvector)
"""

from contextlib import contextmanager

import psycopg2

from config import DB_URL


@contextmanager
def get_conn():
    """Context manager que abre y cierra una conexión a la base de datos."""
    conn = psycopg2.connect(DB_URL)
    try:
        yield conn
    finally:
        conn.close()
