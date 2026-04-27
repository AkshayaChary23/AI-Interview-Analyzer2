import re
import hashlib


def valid_email(email: str) -> bool:
    pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
    return bool(re.match(pattern, email))


def valid_password(password: str) -> bool:
    return len(password) >= 6


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()
