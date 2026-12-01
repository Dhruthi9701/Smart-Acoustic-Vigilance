"""Authentication manager for dashboard login and logout flow."""

from dataclasses import dataclass, field
import hashlib
import hmac
from typing import Dict


@dataclass
class AuthManager:
    """Manages operator credentials for the Audio Recognition Dashboard."""

    users: Dict[str, str] = field(default_factory=dict)
    current_user: str | None = None

    def __post_init__(self) -> None:
        if not self.users:
            self.register("admin", "admin123")
            self.register("operator", "sav2025")

    @staticmethod
    def _hash_pw(password: str) -> str:
        return hashlib.sha256(("sav_auth:" + password).encode("utf-8")).hexdigest()

    def register(self, username: str, password: str) -> None:
        """Register or update a dashboard user."""
        self.users[username.strip()] = self._hash_pw(password)

    def login(self, username: str, password: str) -> bool:
        """Validate credentials and set active user."""
        stored = self.users.get(username.strip())
        if stored is None:
            return False
        if hmac.compare_digest(stored, self._hash_pw(password)):
            self.current_user = username.strip()
            return True
        return False

    def logout(self) -> None:
        """Clear active session."""
        self.current_user = None
