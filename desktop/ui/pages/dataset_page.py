import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from threading import Thread
from queue import Queue, Empty

from core.dataset import ExcelDatasetLoader
from ui.settings_panel import SettingsPanel


class DatasetPage(ttk.Frame):
    def __init__(self, parent, state, log, on_loaded):
        super().__init__(parent, padding=16)
        self.state = state
        self.log = log
        self.on_loaded = on_loaded
        self.events = Queue()
        self.loading = False

        self.settings = SettingsPanel(self)
        self.settings.pack(fill="x", pady=(0, 14))

        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=(0, 14))
        self.load_button = ttk.Button(
            actions, text="Load dataset", command=self.load_dataset
        )
        self.load_button.pack(side="left")

        self.status = tk.StringVar(value="No dataset loaded.")
        ttk.Label(self, textvariable=self.status).pack(anchor="w", pady=(0, 8))

        summary = ttk.LabelFrame(self, text="Dataset summary", padding=14)
        summary.pack(fill="x", pady=(0, 14))
        self.summary = tk.StringVar(
            value="Images: 0    Micro: 0    Macro: 0    Individuals: 0"
        )
        ttk.Label(summary, textvariable=self.summary,
                  font=("Arial", 11)).pack(anchor="w")

        ttk.Label(
            self,
            text=(
                "The workbook describes the images. The image root is used "
                "to resolve the paths stored in its rows. The dataset itself "
                "is not copied into the application."
            ),
            wraplength=800,
            foreground="gray",
        ).pack(anchor="w", pady=8)

    def load_dataset(self):
        if self.loading:
            return

        settings = self.settings.get_settings()
        if not settings["excel_path"] or not settings["images_root"]:
            messagebox.showerror(
                "Missing dataset location",
                "Select both the Excel workbook and image source root.",
            )
            return

        if not Path(settings["excel_path"]).is_file():
            messagebox.showerror("Invalid workbook", "The Excel file does not exist.")
            return
        if not Path(settings["images_root"]).is_dir():
            messagebox.showerror("Invalid image root", "The image folder does not exist.")
            return

        self.loading = True
        self.load_button.configure(state="disabled")
        self.status.set("Loading and validating dataset…")
        self.log.write("Loading dataset workbook.")

        Thread(
            target=self._worker,
            args=(settings,),
            daemon=True,
        ).start()

    def _worker(self, settings):
        try:
            loader = ExcelDatasetLoader()
            dataset = loader.load(
                excel_path=settings["excel_path"],
                images_root=settings["images_root"],
            )
            self.events.put(("loaded", dataset, loader.errors))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                self.loading = False
                self.load_button.configure(state="normal")

                if event[0] == "loaded":
                    _, dataset, errors = event
                    self.state.dataset = dataset
                    self.state.loader_errors = errors
                    report = dataset.validation_report
                    summary = dataset.summary()

                    self.summary.set(
                        f"Images: {summary['total_images']}    "
                        f"Micro: {summary['micro_images']}    "
                        f"Macro: {summary['macro_images']}    "
                        f"Individuals: {summary['individuals']}"
                    )

                    if report.is_valid:
                        self.status.set("Dataset loaded.")
                        self.log.write("Dataset loaded successfully.")
                    else:
                        self.status.set("Dataset loaded with validation errors.")
                        self.log.write("Dataset has validation errors.", "ERROR")

                    for warning in report.warnings:
                        self.log.write(warning, "WARNING")
                    for error in report.errors:
                        self.log.write(error, "ERROR")
                    for error in errors:
                        self.log.write(
                            f"Excel row {error['row']}: {error['error']}", "ERROR"
                        )

                    self.on_loaded()
                else:
                    self.status.set("Dataset loading failed.")
                    self.log.write(event[1], "ERROR")
                    messagebox.showerror("Dataset loading error", event[1])
        except Empty:
            pass
