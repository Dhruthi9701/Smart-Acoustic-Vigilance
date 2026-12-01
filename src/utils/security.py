"""Security, hashing, and timestamp helpers."""

from datetime import datetime, timezone
import hashlib
import hmac


def hash_secret(secret: str, salt: str = "sav_vigilance_salt") -> str:
    """Return a SHA-256 hex digest for a secret verification answer or password."""
    normalized = secret.strip().lower().encode("utf-8")
    return hashlib.sha256(salt.encode("utf-8") + b":" + normalized).hexdigest()


def verify_secret(candidate: str, expected_hash: str, salt: str = "sav_vigilance_salt") -> bool:
    """Constant-time comparison between candidate secret and stored SHA-256 hash."""
    candidate_hash = hash_secret(candidate, salt=salt)
    return hmac.compare_digest(candidate_hash, expected_hash)


def utc_timestamp_str() -> str:
    """Return formatted local/UTC timestamp string for forensic logs."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def local_timestamp_str() -> str:
    """Return formatted local timestamp string matching alert templates."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
