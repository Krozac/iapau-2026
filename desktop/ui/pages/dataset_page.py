import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from threading import Thread
from queue import Queue, Empty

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
            actions, text="Charger le jeu de données", command=self.load_dataset
        )
        self.load_button.pack(side="left")

        self.status = tk.StringVar(value="Aucun jeu de données chargé.")
        ttk.Label(self, textvariable=self.status).pack(anchor="w", pady=(0, 8))

        summary = ttk.LabelFrame(self, text="Résumé du jeu de données", padding=14)
        summary.pack(fill="x", pady=(0, 14))
        self.summary = tk.StringVar(
            value="Images : 0    Micro : 0    Macro : 0    Individus : 0"
        )
        ttk.Label(summary, textvariable=self.summary,
                  font=("Arial", 11)).pack(anchor="w")

        ttk.Label(
            self,
            text=(
                "Le fichier CSV décrit les images. Le dossier racine sert "
                "à retrouver les chemins indiqués dans ses lignes. Le jeu de données "
                "n’est pas copié dans l?application."
            ),
            wraplength=800,
            foreground="gray",
        ).pack(anchor="w", pady=8)

    def load_dataset(self):
        if self.loading:
            return

        settings = self.settings.get_settings()
        if not settings["csv_path"] or not settings["images_root"]:
            messagebox.showerror(
                "Emplacement du jeu de données manquant",
                "Sélectionnez le fichier CSV et le dossier racine des images.",
            )
            return

        if not Path(settings["csv_path"]).is_file():
            messagebox.showerror("Fichier CSV invalide", "Le fichier CSV n’existe pas.")
            return
        if not Path(settings["images_root"]).is_dir():
            messagebox.showerror("Dossier d’images invalide", "Le dossier d’images n’existe pas.")
            return

        self.loading = True
        self.load_button.configure(state="disabled")
        self.status.set("Chargement et validation du jeu de données…")
        self.log.write("Chargement du fichier CSV.")

        Thread(
            target=self._worker,
            args=(settings,),
            daemon=True,
        ).start()

    def _worker(self, settings):
        try:
            from core.dataset import CSVDatasetLoader
            loader = CSVDatasetLoader()
            dataset = loader.load(
                csv_path=settings["csv_path"],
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
                        f"Micro : {summary['micro_images']}    "
                        f"Macro : {summary['macro_images']}    "
                        f"Individus: {summary['individuals']}"
                    )

                    if report.is_valid:
                        self.status.set("Jeu de données chargé.")
                        self.log.write("Jeu de données chargé avec succès.")
                    else:
                        self.status.set("Jeu de données chargé avec des erreurs de validation.")
                        self.log.write("Le jeu de données comporte des erreurs de validation.", "ERROR")

                    for warning in report.warnings:
                        self.log.write(warning, "WARNING")
                    for error in report.errors:
                        self.log.write(error, "ERROR")
                    for error in errors:
                        self.log.write(
                            f"Ligne CSV {error['row']}: {error['error']}", "ERROR"
                        )

                    self.on_loaded()
                else:
                    self.status.set("échec du chargement du jeu de données.")
                    self.log.write(event[1], "ERROR")
                    messagebox.showerror("Erreur de chargement", event[1])
        except Empty:
            pass
