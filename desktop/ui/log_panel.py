import tkinter as tk
from tkinter import ttk
from datetime import datetime


class LogPanel(ttk.LabelFrame):

    def __init__(self, parent):
        super().__init__(
            parent,
            text="Processing log",
            padding=10,
        )

        self._build()

    def _build(self):

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.text = tk.Text(
            self,
            height=12,
            wrap="word",
            state="disabled",
            font=("Courier", 9),
        )

        scrollbar = ttk.Scrollbar(
            self,
            orient="vertical",
            command=self.text.yview,
        )

        self.text.configure(
            yscrollcommand=scrollbar.set
        )

        self.text.grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        scrollbar.grid(
            row=0,
            column=1,
            sticky="ns",
        )

    def write(self, message, level="INFO"):

        timestamp = datetime.now().strftime("%H:%M:%S")

        self.text.configure(state="normal")

        self.text.insert(
            "end",
            f"[{timestamp}] [{level}] {message}\n",
        )

        self.text.see("end")
        self.text.configure(state="disabled")

    def clear(self):

        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")