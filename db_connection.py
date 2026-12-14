
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


@st.cache_resource
def get_db_engine():

    db_config = st.secrets["postgres"]

    connection_url = URL.create(
        drivername="postgresql+psycopg2",
        username=db_config["username"],
        password=db_config["password"],
        host=db_config["host"],
        port=int(db_config["port"]),
        database=db_config["database"]
    )

    engine = create_engine(
        connection_url,
        pool_pre_ping=True
    )

    return engine


def test_db_connection():

    engine = get_db_engine()

    with engine.connect() as connection:

        database_name = connection.execute(
            text("SELECT current_database();")
        ).scalar()

    return database_name
