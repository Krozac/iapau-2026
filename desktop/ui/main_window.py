import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from threading import Thread
from queue import Queue, Empty

from core import process_directory

from ui.settings_panel import SettingsPanel
from ui.log_panel import LogPanel


class MainWindow:

    def __init__(self, root):

        self.root = root
        self.root.title("Nacre Desktop")
        self.root.geometry("850x700")
        self.root.minsize(700, 600)

        self.events = Queue()
        self.processing = False

        self._build()
        self._poll_events()

        self.log.write("Nacre Desktop initialized.")
        self.log.write("Ready.")

    def _build(self):

        container = ttk.Frame(
            self.root,
            padding=20,
        )
        container.pack(fill="both", expand=True)

        # Header
        header = ttk.Frame(container)
        header.pack(fill="x", pady=(0, 20))

        ttk.Label(
            header,
            text="NACRE",
            font=("Arial", 24, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            header,
            text="Image preprocessing and texture analysis",
            font=("Arial", 10),
        ).pack(anchor="w")

        # Settings
        self.settings = SettingsPanel(container)
        self.settings.pack(fill="x", pady=(0, 15))

        # Progress
        progress_frame = ttk.LabelFrame(
            container,
            text="Processing",
            padding=15,
        )
        progress_frame.pack(fill="x", pady=(0, 15))

        self.status_var = tk.StringVar(
            value="Ready"
        )

        self.progress_var = tk.DoubleVar(
            value=0
        )

        ttk.Label(
            progress_frame,
            textvariable=self.status_var,
        ).pack(anchor="w", pady=(0, 8))

        self.progress = ttk.Progressbar(
            progress_frame,
            variable=self.progress_var,
            maximum=100,
            mode="determinate",
        )

        self.progress.pack(fill="x")

        self.counter_var = tk.StringVar(
            value="0 / 0 images"
        )

        ttk.Label(
            progress_frame,
            textvariable=self.counter_var,
        ).pack(anchor="e", pady=(5, 0))

        # Controls
        controls = ttk.Frame(container)
        controls.pack(fill="x", pady=(0, 15))

        self.start_button = ttk.Button(
            controls,
            text="Start processing",
            command=self.start_processing,
        )
        self.start_button.pack(side="left")

        self.clear_button = ttk.Button(
            controls,
            text="Clear log",
            command=self.clear_log,
        )
        self.clear_button.pack(side="right")

        # Log
        self.log = LogPanel(container)
        self.log.pack(fill="both", expand=True)

    def start_processing(self):

        if self.processing:
            return

        settings = self.settings.get_settings()

        # Validate settings
        if not settings["input_dir"]:
            messagebox.showerror(
                "Missing input",
                "Please select an input directory.",
            )
            return

        if not settings["config_path"]:
            messagebox.showerror(
                "Missing configuration",
                "Please select a YAML configuration.",
            )
            return

        if not settings["output_dir"]:
            messagebox.showerror(
                "Missing output",
                "Please select an output directory.",
            )
            return

        if not settings["experiment"]:
            messagebox.showerror(
                "Missing experiment name",
                "Please enter an experiment name.",
            )
            return

        input_dir = Path(settings["input_dir"])
        config_path = Path(settings["config_path"])

        if not input_dir.is_dir():
            messagebox.showerror(
                "Invalid input",
                "The selected input directory does not exist.",
            )
            return

        if not config_path.is_file():
            messagebox.showerror(
                "Invalid configuration",
                "The selected configuration file does not exist.",
            )
            return

        self.processing = True
        self.start_button.configure(state="disabled")

        self.progress_var.set(0)
        self.counter_var.set("0 / 0 images")
        self.status_var.set("Starting processing...")

        self.log.write("Starting dataset processing.")

        worker = Thread(
            target=self._processing_worker,
            args=(settings,),
            daemon=True,
        )

        worker.start()

    def _processing_worker(self, settings):

        def progress_callback(
            completed,
            total,
            image_path,
            status,
        ):
            self.events.put((
                "progress",
                completed,
                total,
                image_path,
                status,
            ))

        try:

            result = process_directory(
                input_dir=settings["input_dir"],
                config_path=settings["config_path"],
                output_dir=settings["output_dir"],
                experiment=settings["experiment"],
                recursive=settings["recursive"],
                progress_callback=progress_callback,
            )

            self.events.put((
                "complete",
                result,
            ))

        except Exception as exc:

            self.events.put((
                "fatal_error",
                str(exc),
            ))

    def _poll_events(self):

        try:

            while True:

                event = self.events.get_nowait()
                event_type = event[0]

                if event_type == "progress":

                    _, completed, total, image_path, status = event

                    percentage = (
                        completed / total * 100
                        if total else 0
                    )

                    self.progress_var.set(percentage)

                    self.counter_var.set(
                        f"{completed} / {total} images"
                    )

                    self.status_var.set(
                        f"Processing: {image_path.name}"
                    )

                    level = (
                        "INFO" if status == "success"
                        else "ERROR"
                    )

                    self.log.write(
                        f"{image_path.name}: {status}",
                        level,
                    )

                elif event_type == "complete":

                    _, result = event

                    self.processing = False
                    self.start_button.configure(
                        state="normal"
                    )

                    self.progress_var.set(100)

                    self.status_var.set(
                        "Processing completed."
                    )

                    self.log.write(
                        "Processing finished."
                    )

                    self.log.write(
                        f"Total: {result['total']}"
                    )

                    self.log.write(
                        f"Processed: {result['processed']}"
                    )

                    self.log.write(
                        f"Failed: {result['failed']}"
                    )

                    if result["failed"]:
                        self.status_var.set(
                            "Completed with errors."
                        )

                elif event_type == "fatal_error":

                    _, error = event

                    self.processing = False
                    self.start_button.configure(
                        state="normal"
                    )

                    self.status_var.set(
                        "Processing failed."
                    )

                    self.log.write(
                        error,
                        "ERROR",
                    )

                    messagebox.showerror(
                        "Processing error",
                        error,
                    )

        except Empty:
            pass

        self.root.after(
            100,
            self._poll_events,
        )

    def clear_log(self):
        self.log.clear()