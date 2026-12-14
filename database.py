
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from getpass import getpass


def create_db_engine():
    # Collect PostgreSQL credentials
    pg_user = input("PostgreSQL username: ")
    pg_password = getpass("PostgreSQL password: ")

    pg_host = input("Host [localhost]: ") or "localhost"
    pg_port = int(input("Port [5433]: ") or "5433")

    pg_database = "E-Commerce Margin Compression & Customer Retention"

    # Build the connection URL safely
    connection_url = URL.create(
        drivername="postgresql+psycopg2",
        username=pg_user,
        password=pg_password,
        host=pg_host,
        port=pg_port,
        database=pg_database
    )

    engine = create_engine(connection_url)

    # Test connection
    with engine.connect() as connection:
        database_name = connection.execute(
            text("SELECT current_database();")
        ).scalar()

    print("\nConnection successful!")
    print("Connected database:", database_name)

    return engine
