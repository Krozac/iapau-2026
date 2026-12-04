import tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path


class SettingsPanel(ttk.LabelFrame):

    def __init__(self, parent):
        super().__init__(parent, text="Source des données", padding=14)
        self.csv_path = tk.StringVar()
        self.images_root = tk.StringVar()
        self._build()

    def _build(self):
        self.columnconfigure(1, weight=1)

        ttk.Label(self, text="Fichier CSV des métadonnées").grid(
            row=0, column=0, sticky="w", pady=5
        )
        ttk.Entry(self, textvariable=self.csv_path).grid(
            row=0, column=1, sticky="ew", padx=8
        )
        ttk.Button(self, text="Parcourir…", command=self._browse_csv).grid(
            row=0, column=2
        )

        ttk.Label(self, text="Dossier racine des images").grid(
            row=1, column=0, sticky="w", pady=5
        )
        ttk.Entry(self, textvariable=self.images_root).grid(
            row=1, column=1, sticky="ew", padx=8
        )
        ttk.Button(self, text="Parcourir…", command=self._browse_images).grid(
            row=1, column=2
        )

        ttk.Label(
            self,
            text="Choisissez le dossier racine utilisé pour retrouver dossier / sous_dossier / nom_image.",
            foreground="gray",
        ).grid(row=2, column=1, sticky="w", pady=(4, 0))

    def _browse_csv(self):
        path = filedialog.askopenfilename(
            title="Sélectionner le fichier CSV",
            filetypes=[("Fichiers CSV", "*.csv"), ("Tous les fichiers", "*.*")],
        )
        if path:
            self.csv_path.set(path)
            parent = Path(path).parent
            # Suggest common layouts, without overriding an explicit choice.
            if not self.images_root.get():
                for candidate in (parent / "Images", parent / "images",
                                  parent / "raw", parent / "Raw"):
                    if candidate.is_dir():
                        self.images_root.set(str(candidate))
                        break

    def _browse_images(self):
        path = filedialog.askdirectory(title="Sélectionner le dossier racine des images")
        if path:
            self.images_root.set(path)

    def get_settings(self):
        return {
            "csv_path": self.csv_path.get().strip(),
            "images_root": self.images_root.get().strip(),
        }
