import jwt

from app.core.config import settings
from app.core.security import create_access_token, hash_password, verify_password


def test_password_hash_is_not_reversible_and_verifies():
    encoded = hash_password("correct-horse-battery-staple")
    assert encoded != "correct-horse-battery-staple"
    assert verify_password("correct-horse-battery-staple", encoded)
    assert not verify_password("wrong-password", encoded)


def test_access_token_has_short_lived_access_claims():
    token = create_access_token(27)
    claims = jwt.decode(token, settings.secret_key, algorithms=["HS256"])
    assert claims["sub"] == "27"
    assert claims["type"] == "access"
    assert "exp" in claims
