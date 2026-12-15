import streamlit as st
from sqlalchemy import create_engine, text


@st.cache_resource
def get_db_engine():
    """Create and cache a secure connection to the hosted Neon database."""
    database_url = st.secrets["DATABASE_URL"]

    # Use Psycopg 3, installed through psycopg[binary].
    if database_url.startswith("postgresql://"):
        database_url = database_url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1
        )

    return create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={"sslmode": "require"}
    )


def test_db_connection():
    """Verify the connection and return the connected database name."""
    engine = get_db_engine()
    with engine.connect() as connection:
        return connection.execute(
            text("SELECT current_database();")
        ).scalar()
