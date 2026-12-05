import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from threading import Thread
from queue import Queue, Empty

from core import DatasetExporter
from core.preprocessing.config import load_config
from core.filters.gabor import GaborFilter
from core.filters.lbp import LBPFilter
from core.filters.structure_tensor import StructureTensorFilter
from core.filters.laws import LawsTextureFilter


MICRO_FILTERS = {
    "Gabor": GaborFilter,
    "LBP": LBPFilter,
    "Tenseur de structure": StructureTensorFilter,
    "Lois de Laws": LawsTextureFilter,
}


def build_micro_filters(configuration):
    """Associe les libellés de l?interface aux filtres de traitement."""
    filters = []
    for display_name, params in configuration.items():
        try:
            filter_class = MICRO_FILTERS[display_name]
        except KeyError as exc:
            raise ValueError(f"Filtre micro inconnu : {display_name}") from exc
        storage_dtype = params.pop("storage_dtype", "uint8")
        image_filter = filter_class(**params)
        image_filter.storage_dtype = storage_dtype
        filters.append(image_filter)
    return filters


class AnalysisPage(ttk.Frame):
    def __init__(self, parent, state, log, get_filter_configuration):
        super().__init__(parent, padding=16)
        self.state = state
        self.log = log
        self.get_filter_configuration = get_filter_configuration
        self.events = Queue()
        self.running = False

        ttk.Label(self, text="Exécution de l’analyse",
                  font=("Arial", 16, "bold")).pack(anchor="w", pady=(0, 12))
        self.summary = tk.StringVar(value="Chargez un jeu de données et sélectionnez des images pour commencer.")
        ttk.Label(self, textvariable=self.summary, justify="left",
                  wraplength=850).pack(anchor="w", pady=(0, 14))

        output_frame = ttk.LabelFrame(self, text="Dossier de destination", padding=12)
        output_frame.pack(fill="x", pady=(0, 10))
        self.output_dir = tk.StringVar()
        output_frame.columnconfigure(0, weight=1)
        ttk.Entry(output_frame, textvariable=self.output_dir).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(output_frame, text="Parcourir…", command=self._browse_output).grid(
            row=0, column=1)

        self.save_png = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self, text="Enregistrer des aperçus PNG (facultatif, désactivé par défaut)",
            variable=self.save_png,
        ).pack(anchor="w", pady=(0, 8))

        worker_frame = ttk.Frame(self)
        worker_frame.pack(anchor="w", pady=(0, 10))
        ttk.Label(worker_frame, text="Tâches en parallèle :").pack(side="left")
        self.max_workers = tk.IntVar(value=4)
        ttk.Spinbox(
            worker_frame, from_=1, to=16, width=5,
            textvariable=self.max_workers,
        ).pack(side="left", padx=(8, 6))
        ttk.Label(
            worker_frame, text="(4 est une valeur de départ prudente)",
            foreground="gray",
        ).pack(side="left")

        self.progress = tk.StringVar(value="Prêt.")
        ttk.Label(self, textvariable=self.progress).pack(anchor="w", pady=(0, 8))
        self.run_button = ttk.Button(self, text="Exporter le jeu de données d’entraînement",
                                     command=self.run_analysis)
        self.run_button.pack(anchor="w")
        ttk.Label(
            self,
            text=("L’export crée un jeu de données d’entraînement autonome pour les images micro : archives NPZ de caractéristiques, "
                  "étiquettes taxonomiques, manifeste, paramètres des filtres et fichier README. "
                  "L’export des images macro n’est pas encore disponible."),
            wraplength=850, foreground="gray",
        ).pack(anchor="w", pady=(12, 0))

    def _browse_output(self):
        path = filedialog.askdirectory(title="Sélectionner le dossier de destination")
        if path:
            self.output_dir.set(path)
            self.state.output_dir = path

    def refresh(self):
        selected = self.state.selected_records
        try:
            filters = self.get_filter_configuration()
        except (ValueError, TypeError) as exc:
            self.summary.set(f"Paramètres de filtres invalides : {exc}")
            return
        micro_count = sum(r.modality.value == "micro" for r in selected)
        macro_count = sum(r.modality.value == "macro" for r in selected)
        self.summary.set(
            f"Images sélectionnées : {len(selected)}\nImages micro : {micro_count}\n"
            f"Images macro : {macro_count}\n\n"
            f"Filtres micro : {', '.join(filters['micro']) or 'Aucun'}\n"
            f"Filtres macro : {', '.join(filters['macro']) or 'Aucun'}\n\n"
            f"Destination : {self.output_dir.get() or 'Non sélectionnée'}"
        )
        self.state.output_dir = self.output_dir.get()
        self.state.selected_filters = filters

    def run_analysis(self):
        if self.running:
            return
        if self.state.dataset is None:
            messagebox.showwarning("Aucun jeu de données", "Chargez d’abord un jeu de données.")
            return
        selected = list(self.state.selected_records)
        if not selected:
            messagebox.showwarning("Aucune sélection", "Sélectionnez d’abord des images dans le catalogue.")
            return
        output = self.output_dir.get().strip()
        if not output:
            messagebox.showwarning("Destination requise", "Choisissez un dossier de destination.")
            return
        try:
            config = self.get_filter_configuration()
            micro_filters = build_micro_filters(config["micro"])
        except Exception as exc:
            messagebox.showerror("Paramètres des filtres", str(exc))
            return

        lossy_filters = [
            f"{image_filter.name}: {image_filter.storage_dtype}"
            for image_filter in micro_filters
            if image_filter.name.lower() != "lbp"
            and getattr(image_filter, "storage_dtype", "float32") in ("uint8", "float16")
        ]
        if lossy_filters:
            warning = (
                "Certaines cartes de caractéristiques seront enregistrées avec une précision réduite :\n\n"
                + "\n".join(lossy_filters)
                + "\n\nuint8 applique une quantification par canal ; float16 "
                  "utilise une représentation à virgule flottante moins précise. Les deux méthodes "
                  "entraînent une perte de précision. Les calculs des filtres restent en float32.\n\n"
                  "Continuer l’export ?"
            )
            if not messagebox.askyesno("Précision de stockage réduite", warning, icon="warning"):
                return

        micro_records = [r for r in selected if r.modality.value == "micro"]
        macro_records = [r for r in selected if r.modality.value == "macro"]
        if not micro_filters and micro_records:
            messagebox.showwarning("Aucun filtre micro", "Activez au moins un filtre micro.")
            return
        if macro_records:
            messagebox.showwarning(
                "Images macro exclues",
                f"{len(macro_records)} images macro sélectionnées ne seront pas exportées. "
                "L’export actuel prend uniquement en charge les images micro. "
                "Sélectionnez des images micro pour créer ce jeu de données.",
            )
        if not micro_records:
            messagebox.showinfo(
                "Aucune image micro",
                "L’export actuel prend uniquement en charge les images micro.",
            )
            return

        self.running = True
        self.run_button.configure(state="disabled")
        self.progress.set("Préparation de l’export du jeu de données…")
        self.state.output_dir = output
        self.state.selected_filters = config
        # The YAML file is the editable source of truth for preprocessing settings.
        project_root = Path(__file__).resolve().parents[3]
        preprocessing_config_path = project_root / "configs" / "filters.yaml"
        try:
            file_config = load_config(preprocessing_config_path)
            roi_config = file_config.get("micro_preprocessing", {}).get("roi_crop", {})
        except FileNotFoundError:
            roi_config = {}
            self.log.write(
                f"Configuration ROI introuvable : {preprocessing_config_path}; "
                "aucun recadrage ne sera appliqué.",
                "WARNING",
            )
        dataset_root = Path(output) / "nacre_training_dataset"
        if dataset_root.exists() and any(dataset_root.iterdir()):
            dataset_root = Path(output) / (
                "nacre_training_dataset_" + __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
            )
        Thread(
            target=self._worker,
            args=(micro_records, micro_filters, dataset_root,
                  self.save_png.get(), self.max_workers.get(),
                  self.state.dataset.images_root, self.state.dataset.source_csv,
                  len(macro_records), roi_config),
            daemon=True,
        ).start()

    def _worker(self, micro_records, micro_filters, dataset_root,
                save_png, max_workers, images_root, source_csv, skipped_macro,
                roi_config):
        try:
            exporter = DatasetExporter(
                output_dir=dataset_root,
                filters=micro_filters,
                save_visualizations=save_png,
                compress=True,
                use_cache=False,
                max_workers=max_workers,
                roi_config=roi_config,
            )
            result = exporter.export(
                micro_records, images_root, source_csv=source_csv,
                progress_callback=lambda i, total, record, status:
                    self.events.put(("progress", i, total, record.filename, status)),
            )
            self.events.put(("complete", result, skipped_macro))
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
                        f"Terminé : {result['processed']} traitées, "
                        f"{result['failed']} en échec ; {skipped_macro} images macro ignorées."
                    )
                    self.log.write(
                        f"Jeu de données créé : {result['processed']} traitées, "
                        f"{result['failed']} en échec. Destination : {result['dataset_dir']}"
                    )
                    for error in result["errors"]:
                        self.log.write(f"{error['source']}: {error['error']}", "ERROR")
                    messagebox.showinfo(
                        "Jeu de données créé",
                        self.progress.get() + f"\n\nJeu de données : {result['dataset_dir']}",
                    )
                elif event[0] == "fatal":
                    self.running = False
                    self.run_button.configure(state="normal")
                    self.progress.set("échec du traitement.")
                    self.log.write(event[1], "ERROR")
                    messagebox.showerror("échec du traitement", event[1])
        except Empty:
            pass
