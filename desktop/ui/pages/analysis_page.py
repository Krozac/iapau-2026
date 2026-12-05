import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from threading import Thread
from queue import Queue, Empty

def build_micro_filters(configuration):
    """Instantiate selected micro filters on demand."""
    from core.filters.gabor import GaborFilter
    from core.filters.lbp import LBPFilter
    from core.filters.structure_tensor import StructureTensorFilter
    from core.filters.laws import LawsTextureFilter

    micro_filters = {
        "Gabor": GaborFilter,
        "LBP": LBPFilter,
        "Tenseur de structure": StructureTensorFilter,
        "Lois de Laws": LawsTextureFilter,
    }
    filters = []
    for display_name, params in configuration.items():
        try:
            filter_class = micro_filters[display_name]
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
        self.dataset_name = tk.StringVar(value="nacre_training_dataset")
        output_frame.columnconfigure(0, weight=1)
        ttk.Entry(output_frame, textvariable=self.output_dir).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(output_frame, text="Parcourir…", command=self._browse_output).grid(
            row=0, column=1)
        ttk.Label(output_frame, text="Nom du dossier du jeu de données").grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(output_frame, textvariable=self.dataset_name).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(3, 0))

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
        ttk.Label(worker_frame, text="  Taille max. macro (px) :").pack(side="left")
        self.macro_max_dimension = tk.IntVar(value=1600)
        ttk.Spinbox(
            worker_frame, from_=256, to=8192, increment=256, width=7,
            textvariable=self.macro_max_dimension,
        ).pack(side="left", padx=(6, 0))

        self.progress = tk.StringVar(value="Prêt.")
        ttk.Label(self, textvariable=self.progress).pack(anchor="w", pady=(0, 8))
        self.run_button = ttk.Button(self, text="Exporter le jeu de données d’entraînement",
                                     command=self.run_analysis)
        self.run_button.pack(anchor="w")
        ttk.Label(
            self,
            text=("L’export micro produit les caractéristiques par image et les étiquettes. "
                  "L’export macro traite les acquisitions en séries par échantillon et produit "
                  "un fichier NPZ avec les images, les cartes calculées et les métadonnées."),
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
            f"Destination : {Path(self.output_dir.get()) / self.dataset_name.get().strip() if self.output_dir.get() else 'Non sélectionnée'}"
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
        dataset_name = self.dataset_name.get().strip()
        invalid_name_chars = '<>:"/\\|?*'
        if (not dataset_name or dataset_name in (".", "..")
                or any(char in dataset_name for char in invalid_name_chars)
                or dataset_name.endswith((".", " "))):
            messagebox.showerror(
                "Nom de dossier invalide",
                "Saisissez un nom valide, sans séparateur de chemin ni caractère réservé.",
            )
            return
        self.dataset_name.set(dataset_name)
        try:
            config = self.get_filter_configuration()
        except Exception as exc:
            messagebox.showerror("Paramètres des filtres", str(exc))
            return

        macro_filter_instances = []
        try:
            from core.filters.macro import IridescenceDescriptorFilter, PlanarNormalFilter
            macro_filters = {
                "Descripteurs d'iridescence": IridescenceDescriptorFilter,
                "Estimation de la carte des normales": PlanarNormalFilter,
            }
            for name, params in config["macro"].items():
                macro_filter_instances.append(macro_filters[name](**params))
        except Exception as exc:
            messagebox.showerror("Paramètres des filtres macro", str(exc))
            return

        micro_records = [r for r in selected if r.modality.value == "micro"]
        macro_records = [r for r in selected if r.modality.value == "macro"]
        try:
            micro_filters = build_micro_filters(config["micro"]) if micro_records else []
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

        if not micro_filters and micro_records:
            messagebox.showwarning("Aucun filtre micro", "Activez au moins un filtre micro.")
            return
        if macro_records and not macro_filter_instances:
            messagebox.showwarning("Aucun filtre macro", "Activez au moins un filtre macro.")
            return
        if not micro_records and not macro_records:
            messagebox.showinfo(
                "Aucune image sélectionnée",
                "Sélectionnez des images micro ou macro dans le catalogue.",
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
            from core.preprocessing.config import load_config
            file_config = load_config(preprocessing_config_path)
            roi_config = file_config.get("micro_preprocessing", {}).get("roi_crop", {})
        except FileNotFoundError:
            roi_config = {}
            self.log.write(
                f"Configuration ROI introuvable : {preprocessing_config_path}; "
                "aucun recadrage ne sera appliqué.",
                "WARNING",
            )
        dataset_root = Path(output) / dataset_name
        if dataset_root.exists() and any(dataset_root.iterdir()):
            self.running = False
            self.run_button.configure(state="normal")
            messagebox.showerror(
                "Dossier déjà utilisé",
                f"Le dossier « {dataset_name} » contient déjà des fichiers. Choisissez un autre nom pour préserver son contenu.",
            )
            return
        Thread(
            target=self._worker,
            args=(micro_records, micro_filters, dataset_root,
                  macro_records, macro_filter_instances,
                  self.save_png.get(), self.max_workers.get(),
                  self.macro_max_dimension.get(),
                  self.state.dataset.images_root, self.state.dataset.source_csv,
                  list(selected),
                  roi_config),
            daemon=True,
        ).start()

    def _worker(self, micro_records, micro_filters, dataset_root,
                macro_records, macro_filters,
                save_png, max_workers, macro_max_dimension,
                images_root, source_csv, selected_records, roi_config):
        try:
            from core import DatasetExporter
            from core.pipelines.macro import MacroSeriesPipeline
            from core.training_dataset import write_combined_dataset_metadata

            micro_result = None
            macro_result = None
            if micro_records:
                exporter = DatasetExporter(
                    output_dir=dataset_root / "micro",
                    filters=micro_filters,
                    save_visualizations=save_png,
                    compress=True,
                    use_cache=False,
                    max_workers=max_workers,
                    roi_config=roi_config,
                )
                micro_result = exporter.export(
                    micro_records, images_root, source_csv=source_csv,
                    progress_callback=lambda i, total, record, status:
                        self.events.put(("progress", i, total, record.filename, status)),
                )
            if macro_records:
                pipeline = MacroSeriesPipeline(
                    filters=macro_filters,
                    output_dir=dataset_root / "macro",
                    experiment="",
                    save_visualizations=save_png,
                    max_dimension=macro_max_dimension,
                    compress=False,
                )
                macro_result = pipeline.process(
                    macro_records, images_root,
                    progress_callback=lambda i, total, series_id, status:
                        self.events.put(("progress", i, total, series_id, status)),
                )
            combined_result = write_combined_dataset_metadata(
                output_dir=dataset_root,
                micro_result=micro_result,
                macro_result=macro_result,
                selected_records=selected_records,
                micro_filters=micro_filters,
                macro_filters=macro_filters,
                source_csv=source_csv,
                roi_config=roi_config,
                macro_max_dimension=macro_max_dimension,
            )
            self.events.put(("complete", micro_result, macro_result, combined_result))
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
                    _, micro_result, macro_result, combined_result = event
                    self.running = False
                    self.run_button.configure(state="normal")
                    summaries = []
                    for label, result in (("Micro", micro_result), ("Macro", macro_result)):
                        if result is None:
                            continue
                        processed = result["processed"]
                        failed = result["failed"]
                        summaries.append(f"{label} : {processed} traitées, {failed} en échec")
                        for error in result["errors"]:
                            self.log.write(f"{error.get('source', error.get('series_id'))}: {error['error']}", "ERROR")
                    self.progress.set("Terminé : " + " ; ".join(summaries))
                    self.log.write(self.progress.get())
                    messagebox.showinfo(
                        "Export terminé",
                        self.progress.get() + f"\n\nJeu de données : {combined_result['dataset_dir']}",
                    )
                elif event[0] == "fatal":
                    self.running = False
                    self.run_button.configure(state="normal")
                    self.progress.set("échec du traitement.")
                    self.log.write(event[1], "ERROR")
                    messagebox.showerror("échec du traitement", event[1])
        except Empty:
            pass
