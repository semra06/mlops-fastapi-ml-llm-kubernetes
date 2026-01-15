import os
from sqlmodel import create_engine, SQLModel, Session

_engine = None

def get_engine():
    global _engine

    if _engine is None:
        database_url = os.getenv("SQLALCHEMY_DATABASE_URL")

        if not database_url:
            raise RuntimeError(
                "SQLALCHEMY_DATABASE_URL environment variable is not set"
            )

        _engine = create_engine(
            database_url,
            echo=False,
            pool_pre_ping=True
        )

    return _engine


def create_db_and_tables():
    engine = get_engine()
    SQLModel.metadata.create_all(engine)


def get_db():
    engine = get_engine()
    with Session(engine) as session:
        yield session
