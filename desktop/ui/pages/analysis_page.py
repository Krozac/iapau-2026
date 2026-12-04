import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from threading import Thread
from queue import Queue, Empty

from core import MicroImagePipeline, MacroSeriesPipeline
from core.filters.gabor import GaborFilter
from core.filters.lbp import LBPFilter
from core.filters.structure_tensor import StructureTensorFilter
from core.filters.laws import LawsTextureFilter


MICRO_FILTERS = {
    "Gabor": GaborFilter,
    "LBP": LBPFilter,
    "Structure Tensor": StructureTensorFilter,
    "Laws": LawsTextureFilter,
}


def build_micro_filters(configuration):
    """Translate GUI labels and parameters into core filter instances."""
    filters = []
    for display_name, params in configuration.items():
        try:
            filter_class = MICRO_FILTERS[display_name]
        except KeyError as exc:
            raise ValueError(f"Unknown micro filter: {display_name}") from exc
        filters.append(filter_class(**params))
    return filters


class AnalysisPage(ttk.Frame):
    def __init__(self, parent, state, log, get_filter_configuration):
        super().__init__(parent, padding=16)
        self.state = state
        self.log = log
        self.get_filter_configuration = get_filter_configuration
        self.events = Queue()
        self.running = False

        ttk.Label(self, text="Analysis execution",
                  font=("Arial", 16, "bold")).pack(anchor="w", pady=(0, 12))
        self.summary = tk.StringVar(value="Load a dataset and select images to begin.")
        ttk.Label(self, textvariable=self.summary, justify="left",
                  wraplength=850).pack(anchor="w", pady=(0, 14))

        output_frame = ttk.LabelFrame(self, text="Output location", padding=12)
        output_frame.pack(fill="x", pady=(0, 10))
        self.output_dir = tk.StringVar()
        output_frame.columnconfigure(0, weight=1)
        ttk.Entry(output_frame, textvariable=self.output_dir).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(output_frame, text="Browse…", command=self._browse_output).grid(
            row=0, column=1)

        self.save_png = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self, text="Save PNG previews (optional; disabled by default)",
            variable=self.save_png,
        ).pack(anchor="w", pady=(0, 10))

        self.progress = tk.StringVar(value="Ready.")
        ttk.Label(self, textvariable=self.progress).pack(anchor="w", pady=(0, 8))
        self.run_button = ttk.Button(self, text="Run selected pipelines",
                                     command=self.run_analysis)
        self.run_button.pack(anchor="w")
        ttk.Label(
            self,
            text=("Micro images are processed independently. Macro images are grouped "
                  "into complete multi-angle series. Macro algorithms are not yet "
                  "implemented, so macro selections are reported but not processed."),
            wraplength=850, foreground="gray",
        ).pack(anchor="w", pady=(12, 0))

    def _browse_output(self):
        path = filedialog.askdirectory(title="Select analysis output folder")
        if path:
            self.output_dir.set(path)
            self.state.output_dir = path

    def refresh(self):
        selected = self.state.selected_records
        try:
            filters = self.get_filter_configuration()
        except (ValueError, TypeError) as exc:
            self.summary.set(f"Invalid filter parameters: {exc}")
            return
        micro_count = sum(r.modality.value == "micro" for r in selected)
        macro_count = sum(r.modality.value == "macro" for r in selected)
        self.summary.set(
            f"Selected images: {len(selected)}\\nMicro images: {micro_count}\\n"
            f"Macro images: {macro_count}\\n\\n"
            f"Micro filters: {', '.join(filters['micro']) or 'None'}\\n"
            f"Macro filters: {', '.join(filters['macro']) or 'None'}\\n\\n"
            f"Output: {self.output_dir.get() or 'Not selected'}"
        )
        self.state.output_dir = self.output_dir.get()
        self.state.selected_filters = filters

    def run_analysis(self):
        if self.running:
            return
        if self.state.dataset is None:
            messagebox.showwarning("No dataset", "Load a dataset first.")
            return
        selected = list(self.state.selected_records)
        if not selected:
            messagebox.showwarning("No selection", "Select images in Browse first.")
            return
        output = self.output_dir.get().strip()
        if not output:
            messagebox.showwarning("Output required", "Choose an output folder.")
            return
        try:
            config = self.get_filter_configuration()
            micro_filters = build_micro_filters(config["micro"])
        except Exception as exc:
            messagebox.showerror("Filter configuration", str(exc))
            return

        micro_records = [r for r in selected if r.modality.value == "micro"]
        macro_records = [r for r in selected if r.modality.value == "macro"]
        if not micro_filters and micro_records:
            messagebox.showwarning("No micro filters", "Enable at least one micro filter.")
            return
        if config["macro"] and macro_records:
            messagebox.showwarning(
                "Macro filters unavailable",
                "The selected macro entries are placeholders. No macro algorithms "
                "are implemented yet; they cannot be executed.",
            )
            return
        if not micro_records:
            messagebox.showinfo(
                "Macro processing unavailable",
                "Macro series infrastructure is present, but no macro algorithms "
                "are implemented yet.",
            )
            return

        self.running = True
        self.run_button.configure(state="disabled")
        self.progress.set("Starting micro processing…")
        self.state.output_dir = output
        self.state.selected_filters = config
        Thread(
            target=self._worker,
            args=(micro_records, macro_records, micro_filters, output,
                  self.save_png.get(), self.state.dataset.images_root),
            daemon=True,
        ).start()

    def _worker(self, micro_records, macro_records, micro_filters, output,
                save_png, images_root):
        try:
            pipeline = MicroImagePipeline(
                filters=micro_filters,
                output_dir=output,
                save_visualizations=save_png,
                save_montage=False,
                use_cache=False,
            )
            result = pipeline.process(
                micro_records, images_root,
                progress_callback=lambda i, total, record, status:
                    self.events.put(("progress", i, total, record.filename, status)),
            )
            self.events.put(("complete", result, len(macro_records)))
        except Exception as exc:
            self.events.put(("fatal", str(exc)))

    def poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "progress":
                    _, i, total, filename, status = event
                    self.progress.set(f"{i}/{total}: {filename} — {status}")
                elif event[0] == "complete":
                    _, result, skipped_macro = event
                    self.running = False
                    self.run_button.configure(state="normal")
                    self.progress.set(
                        f"Finished: {result['processed']} processed, "
                        f"{result['failed']} failed; {skipped_macro} macro images not run."
                    )
                    self.log.write(
                        f"Micro pipeline complete: {result['processed']} processed, "
                        f"{result['failed']} failed."
                    )
                    for error in result["errors"]:
                        self.log.write(f"{error['source']}: {error['error']}", "ERROR")
                    messagebox.showinfo("Analysis complete", self.progress.get())
                elif event[0] == "fatal":
                    self.running = False
                    self.run_button.configure(state="normal")
                    self.progress.set("Processing failed.")
                    self.log.write(event[1], "ERROR")
                    messagebox.showerror("Processing failed", event[1])
        except Empty:
            pass
