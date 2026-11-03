import os

from sqlalchemy import select

from app.core.database import SessionLocal
from app.core.security import hash_password
from app.models import User


def main() -> None:
    email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
    password = os.environ.get("ADMIN_PASSWORD", "")
    if not email or len(password) < 12:
        raise SystemExit("Set ADMIN_EMAIL and an ADMIN_PASSWORD of at least 12 characters.")
    with SessionLocal() as db:
        if db.scalar(select(User.id).where(User.email == email)):
            raise SystemExit("That account already exists.")
        db.add(User(email=email, password_hash=hash_password(password), role="admin", can_use_ai=True))
        db.commit()
    print(f"Administrator created: {email}")


if __name__ == "__main__":
    main()
