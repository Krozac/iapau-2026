import tkinter as tk
from tkinter import ttk

from ui.app_state import AppState
from ui.log_panel import LogPanel
from ui.pages.dataset_page import DatasetPage
from ui.pages.browse_page import BrowsePage
from ui.pages.filters_page import FiltersPage
from ui.pages.analysis_page import AnalysisPage


class MainWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Nacre Desktop")
        self.root.geometry("1120x820")
        self.root.minsize(900, 650)

        self.state = AppState()
        self._build()

    def _build(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="NACRE", font=("Arial", 23, "bold")).pack(side="left")
        ttk.Label(
            header, text="Image preprocessing and texture analysis",
            foreground="gray",
        ).pack(side="left", padx=14, pady=(7, 0))

        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill="both", expand=True)

        self.log = LogPanel(outer, height=6)
        self.log.pack(fill="x", pady=(10, 0))

        self.dataset_page = DatasetPage(
            self.notebook, self.state, self.log, self._dataset_loaded
        )
        self.browse_page = BrowsePage(
            self.notebook, self.state, self.log, self._selection_changed
        )
        self.filters_page = FiltersPage(self.notebook, self.state, self.log)
        self.analysis_page = AnalysisPage(
            self.notebook, self.state, self.log,
            self.filters_page.get_configuration,
        )

        self.notebook.add(self.dataset_page, text="  1 · Dataset  ")
        self.notebook.add(self.browse_page, text="  2 · Browse  ")
        self.notebook.add(self.filters_page, text="  3 · Filters  ")
        self.notebook.add(self.analysis_page, text="  4 · Analysis  ")

        self.notebook.bind("<<NotebookTabChanged>>", self._tab_changed)

        self.log.write("Nacre Desktop initialized.")
        self.log.write("Load a dataset to populate the catalogue.")
        self._poll()

    def _dataset_loaded(self):
        self.browse_page.set_dataset()
        self.notebook.select(self.browse_page)
        self.log.write("Catalogue is ready.")

    def _selection_changed(self):
        self.analysis_page.refresh()

    def _tab_changed(self, _event=None):
        current = self.notebook.index(self.notebook.select())
        if current == 2:
            try:
                self.filters_page.persist_configuration()
            except (ValueError, TypeError) as exc:
                self.log.write(f"Filter parameter issue: {exc}", "WARNING")
        elif current == 3:
            try:
                self.analysis_page.refresh()
            except (ValueError, TypeError) as exc:
                self.log.write(f"Could not refresh analysis review: {exc}", "WARNING")

    def _poll(self):
        self.dataset_page.poll()
        self.analysis_page.poll()
        self.root.after(100, self._poll)
