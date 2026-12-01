"""Audio Recognition Dashboard GUI matching Fig. 2 of the IEEE paper."""

import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Any, Callable, Optional
import webbrowser

from src.ui.auth import AuthManager
from src.ui.verification_dialog import prompt_secret_question


class AudioRecognitionDashboard:
    """Tkinter GUI implementing the Fig. 2 Audio Recognition Dashboard and controls."""

    def __init__(
        self,
        location_name: str = "Rajarajeshwari Nagar, Bengaluru",
        maps_url: str = "https://www.google.com/maps/place/Rajarajeshwari+Nagar,+Bengaluru",
        zone_name: str = "WARNING ZONE",
        on_analyze_file: Optional[Callable[[str], Any]] = None,
        on_listen_once: Optional[Callable[[], Any]] = None,
        on_verify_answer: Optional[Callable[[Optional[str], float], str]] = None,
        on_trigger_alert: Optional[Callable[[float], str]] = None,
        secret_question: str = "What is your preset safety code?",
    ) -> None:
        self.auth = AuthManager()
        self.location_name = location_name
        self.maps_url = maps_url
        self.zone_name = zone_name
        self.on_analyze_file = on_analyze_file
        self.on_listen_once = on_listen_once
        self.on_verify_answer = on_verify_answer
        self.on_trigger_alert = on_trigger_alert
        self.secret_question = secret_question

        self.is_listening = False
        self.root = tk.Tk()
        self.root.title("Audio Recognition Dashboard")
        self.root.geometry("620x520")
        self.root.configure(bg="#f5f6f8")

        self.header_var = tk.StringVar(value="Idle")
        self.pred_var = tk.StringVar(value="Prediction: Waiting...")
        self.loc_var = tk.StringVar(value=f"Location: {self.location_name}")
        self.zone_var = tk.StringVar(value=f"Zone: {self.zone_name}")
        self.status_var = tk.StringVar(value="Status: Ready")

        self._build_ui()

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg="#f5f6f8", padx=28, pady=20)
        container.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            container,
            textvariable=self.header_var,
            font=("Segoe UI", 20, "bold"),
            bg="#f5f6f8",
            fg="#1f2937",
        ).pack(pady=(6, 12))

        tk.Label(
            container,
            textvariable=self.pred_var,
            font=("Segoe UI", 12, "bold"),
            bg="#f5f6f8",
            fg="#111827",
        ).pack(pady=3)

        tk.Label(
            container,
            textvariable=self.loc_var,
            font=("Segoe UI", 11),
            bg="#f5f6f8",
            fg="#374151",
        ).pack(pady=3)

        tk.Label(
            container,
            textvariable=self.zone_var,
            font=("Segoe UI", 11, "bold"),
            bg="#f5f6f8",
            fg="#b45309",
        ).pack(pady=(3, 14))

        tk.Button(
            container,
            text="Open in Google Maps",
            command=lambda: webbrowser.open(self.maps_url),
            bg="#1a73e8",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            height=2,
            cursor="hand2",
        ).pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            container,
            textvariable=self.status_var,
            font=("Segoe UI", 10, "italic"),
            bg="#f5f6f8",
            fg="#4b5563",
        ).pack(pady=(0, 10))

        tk.Button(
            container,
            text="Start Recognition",
            command=self.start_recognition,
            bg="#43a047",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            height=2,
            cursor="hand2",
        ).pack(fill=tk.X, pady=5)

        tk.Button(
            container,
            text="Stop Recognition",
            command=self.stop_recognition,
            bg="#e53935",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            height=2,
            cursor="hand2",
        ).pack(fill=tk.X, pady=5)

        tk.Button(
            container,
            text="Analyze Audio File (.wav)",
            command=self.analyze_wav_file,
            bg="#374151",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            height=1,
            cursor="hand2",
        ).pack(fill=tk.X, pady=5)

        tk.Button(
            container,
            text="Logout",
            command=self.logout,
            bg="#6b7280",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            height=2,
            cursor="hand2",
        ).pack(fill=tk.X, pady=5)

    def start_recognition(self) -> None:
        """Activate live acoustic monitoring."""
        self.is_listening = True
        self.header_var.set("Listening")
        self.status_var.set("Status: Listening...")
        if self.on_listen_once is not None:
            threading.Thread(target=self._listen_worker, daemon=True).start()

    def _listen_worker(self) -> None:
        while self.is_listening and self.on_listen_once is not None:
            result = self.on_listen_once()
            if result is not None:
                self.root.after(0, lambda r=result: self._handle_prediction(r))
            break

    def stop_recognition(self) -> None:
        """Pause acoustic monitoring."""
        self.is_listening = False
        self.header_var.set("Stopped")
        self.status_var.set("Status: Recognition stopped.")

    def analyze_wav_file(self) -> None:
        """Allow operator to test classification on a local WAV file."""
        path = filedialog.askopenfilename(
            title="Select Audio File", filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
        )
        if not path or self.on_analyze_file is None:
            return
        result = self.on_analyze_file(path)
        self._handle_prediction(result)

    def _handle_prediction(self, result: Any) -> None:
        label = getattr(result, "label", "Unknown")
        conf = getattr(result, "confidence", 0.0)
        is_scream = getattr(result, "is_scream", False)
        self.pred_var.set(f"Prediction: {label} ({conf:.1%})")
        if is_scream:
            self.status_var.set("Status: Scream detected! Verifying...")
            ans, elapsed = prompt_secret_question(self.root, self.secret_question)
            if self.on_verify_answer is not None:
                outcome = self.on_verify_answer(ans, elapsed)
                self.status_var.set(f"Status: {outcome}")
                if "Alert" in outcome and self.on_trigger_alert is not None:
                    alert_msg = self.on_trigger_alert(conf)
                    messagebox.showwarning("SOS Alert Triggered", alert_msg)

    def logout(self) -> None:
        """Log out and close the dashboard window."""
        self.is_listening = False
        self.auth.logout()
        self.root.destroy()

    def run(self) -> None:
        """Start the Tkinter event loop."""
        self.root.mainloop()
