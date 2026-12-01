"""Unit tests for login screen module import and AuthManager integration."""

from src.ui.auth import AuthManager
from src.ui.login_screen import prompt_login


def test_login_module_exports_callable():
    assert callable(prompt_login)
    auth = AuthManager()
    assert auth.login("operator", "sav2025") is True
