import os

os.environ["APP_ENV"] = "test"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base, get_db
from app.core.ratelimit import limiter
from app.core.security import hash_password
from app.main import app
from app.models import User


@pytest.fixture(autouse=True)
def reset_rate_limits():
    """Keep per-test login/API counters isolated across the suite."""
    limiter.reset()
    yield


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    test_session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(engine)
    with test_session() as db:
        db.add_all(
            [
                User(
                    email="admin@example.com",
                    password_hash=hash_password("Admin-password-123"),
                    role="admin",
                    can_use_ai=True,
                ),
                User(
                    email="member@example.com",
                    password_hash=hash_password("Member-password-123"),
                    role="user",
                    can_use_ai=False,
                ),
            ]
        )
        db.commit()

    def override_get_db():
        with test_session() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(engine)
    engine.dispose()
