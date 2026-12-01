"""Login window for operator authentication before launching the Dashboard."""

import tkinter as tk
from tkinter import messagebox, ttk

from src.ui.auth import AuthManager


def prompt_login(auth_manager: AuthManager) -> bool:
    """Display a Tkinter login dialog; return True if login succeeds."""
    root = tk.Tk()
    root.title("Smart Acoustic Vigilance — Login")
    root.geometry("360x220")
    root.resizable(False, False)

    state = {"authenticated": False}
    user_var = tk.StringVar(value="admin")
    pass_var = tk.StringVar()

    ttk.Label(root, text="Operator Login", font=("Segoe UI", 13, "bold")).pack(pady=(14, 10))

    form = ttk.Frame(root, padding=8)
    form.pack(fill=tk.X, padx=20)
    ttk.Label(form, text="Username:").grid(row=0, column=0, sticky=tk.W, pady=4)
    ttk.Entry(form, textvariable=user_var, width=24).grid(row=0, column=1, pady=4)
    ttk.Label(form, text="Password:").grid(row=1, column=0, sticky=tk.W, pady=4)
    ttk.Entry(form, textvariable=pass_var, show="*", width=24).grid(row=1, column=1, pady=4)

    def attempt_login() -> None:
        if auth_manager.login(user_var.get(), pass_var.get()):
            state["authenticated"] = True
            root.destroy()
        else:
            messagebox.showerror("Login Failed", "Invalid username or password.")

    ttk.Button(root, text="Login", command=attempt_login).pack(pady=12)
    root.bind("<Return>", lambda _e: attempt_login())
    root.mainloop()
    return state["authenticated"]
