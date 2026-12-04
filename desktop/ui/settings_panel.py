import tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path


class SettingsPanel(ttk.LabelFrame):
    """Reusable dataset source selector."""

    def __init__(self, parent):
        super().__init__(parent, text="Dataset source", padding=14)
        self.excel_path = tk.StringVar()
        self.images_root = tk.StringVar()
        self._build()

    def _build(self):
        self.columnconfigure(1, weight=1)

        ttk.Label(self, text="Excel workbook").grid(
            row=0, column=0, sticky="w", pady=5
        )
        ttk.Entry(self, textvariable=self.excel_path).grid(
            row=0, column=1, sticky="ew", padx=8
        )
        ttk.Button(self, text="Browse…", command=self._browse_excel).grid(
            row=0, column=2
        )

        ttk.Label(self, text="Image source root").grid(
            row=1, column=0, sticky="w", pady=5
        )
        ttk.Entry(self, textvariable=self.images_root).grid(
            row=1, column=1, sticky="ew", padx=8
        )
        ttk.Button(self, text="Browse…", command=self._browse_images).grid(
            row=1, column=2
        )

        ttk.Label(
            self,
            text="Choose the root used to resolve dossier / sous_dossier / nom_image.",
            foreground="gray",
        ).grid(row=2, column=1, sticky="w", pady=(4, 0))

    def _browse_excel(self):
        path = filedialog.askopenfilename(
            title="Select dataset workbook",
            filetypes=[("Excel workbooks", "*.xlsx *.xls"), ("All files", "*.*")],
        )
        if path:
            self.excel_path.set(path)
            parent = Path(path).parent
            # Suggest common layouts, without overriding an explicit choice.
            if not self.images_root.get():
                for candidate in (parent / "Images", parent / "images",
                                  parent / "raw", parent / "Raw"):
                    if candidate.is_dir():
                        self.images_root.set(str(candidate))
                        break

    def _browse_images(self):
        path = filedialog.askdirectory(title="Select image source root")
        if path:
            self.images_root.set(path)

    def get_settings(self):
        return {
            "excel_path": self.excel_path.get().strip(),
            "images_root": self.images_root.get().strip(),
        }
