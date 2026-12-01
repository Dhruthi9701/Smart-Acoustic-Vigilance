"""Modal Tkinter dialog for the Scream Verification Secret Question."""

import tkinter as tk
from tkinter import ttk
from typing import Optional


def prompt_secret_question(
    parent: tk.Misc, question: str, timeout_sec: int = 15
) -> tuple[Optional[str], float]:
    """Display a modal verification dialog with countdown; returns (answer_or_none, elapsed_sec)."""
    dialog = tk.Toplevel(parent)
    dialog.title("Scream Verification Required")
    dialog.geometry("400x210")
    dialog.resizable(False, False)
    dialog.grab_set()

    result: dict = {"answer": None, "elapsed": float(timeout_sec)}
    remaining = {"sec": int(timeout_sec)}

    ttk.Label(
        dialog,
        text="Potential Scream Detected!",
        font=("Segoe UI", 12, "bold"),
        foreground="#d93025",
    ).pack(pady=(14, 6))

    ttk.Label(dialog, text=question, font=("Segoe UI", 10), wraplength=360).pack(pady=(0, 8))

    entry_var = tk.StringVar()
    entry = ttk.Entry(dialog, textvariable=entry_var, show="*", width=34)
    entry.pack(pady=4)
    entry.focus_set()

    timer_lbl = ttk.Label(dialog, text=f"Auto-alert in {remaining['sec']}s", font=("Segoe UI", 9))
    timer_lbl.pack(pady=4)

    def on_submit() -> None:
        result["answer"] = entry_var.get()
        result["elapsed"] = float(timeout_sec - remaining["sec"])
        dialog.destroy()

    def on_cancel() -> None:
        result["answer"] = None
        result["elapsed"] = float(timeout_sec)
        dialog.destroy()

    btn_frame = ttk.Frame(dialog)
    btn_frame.pack(pady=10)
    ttk.Button(btn_frame, text="Verify Answer", command=on_submit).pack(side=tk.LEFT, padx=6)
    ttk.Button(btn_frame, text="Trigger Alert Now", command=on_cancel).pack(side=tk.LEFT, padx=6)

    def tick() -> None:
        remaining["sec"] -= 1
        if remaining["sec"] <= 0:
            on_cancel()
            return
        timer_lbl.config(text=f"Auto-alert in {remaining['sec']}s")
        dialog.after(1000, tick)

    dialog.bind("<Return>", lambda _e: on_submit())
    dialog.after(1000, tick)
    parent.wait_window(dialog)
    return result["answer"], result["elapsed"]
