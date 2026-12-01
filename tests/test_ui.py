"""Unit tests for UI authentication manager."""

from src.ui import AuthManager


def test_auth_manager_login_and_logout():
    auth = AuthManager()
    assert auth.login("admin", "admin123") is True
    assert auth.current_user == "admin"
    assert auth.login("admin", "wrong") is False
    auth.logout()
    assert auth.current_user is None
