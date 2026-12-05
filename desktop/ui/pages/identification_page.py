import json
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from tkinter import filedialog, messagebox, ttk


class IdentificationPage(ttk.Frame):
    LEVELS = ("classe", "ordre", "famille")

    def __init__(self, parent, log):
        super().__init__(parent, padding=16)
        self.log = log
        self.events = Queue()
        self.busy = False
        self.image_paths = []
        self.model_dir = tk.StringVar(value=str(Path(__file__).resolve().parents[3] / "models" / "gabor"))
        self.patch_enabled = tk.BooleanVar(value=False)
        self.patch_count = tk.IntVar(value=24)
        self.patch_size = tk.IntVar(value=256)
        self.status = tk.StringVar(value="Choisissez un dossier de modèle et les images d’un même individu.")
        self.result = tk.StringVar(value="Aucune prédiction.")

        ttk.Label(
            self,
            text=("Chargez un dossier contenant les trois modèles (.joblib) et son "
                  "inference_config.json, puis sélectionnez une ou plusieurs images micro "
                  "du même individu."),
            wraplength=850,
        ).pack(anchor="w", pady=(0, 12))

        model_frame = ttk.LabelFrame(self, text="Modèle", padding=12)
        model_frame.pack(fill="x", pady=(0, 10))
        model_frame.columnconfigure(0, weight=1)
        ttk.Entry(model_frame, textvariable=self.model_dir).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(model_frame, text="Parcourir…", command=self._browse_model).grid(row=0, column=1)
        ttk.Button(model_frame, text="Charger le modèle", command=self._load_config).grid(
            row=0, column=2, padx=(8, 0)
        )

        images_frame = ttk.LabelFrame(self, text="Images du même individu", padding=12)
        images_frame.pack(fill="x", pady=(0, 10))
        ttk.Button(images_frame, text="Sélectionner les images…", command=self._browse_images).pack(anchor="w")
        self.image_summary = tk.StringVar(value="Aucune image sélectionnée.")
        ttk.Label(images_frame, textvariable=self.image_summary).pack(anchor="w", pady=(8, 0))

        prep_frame = ttk.LabelFrame(self, text="Préparation reproductible", padding=12)
        prep_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(
            prep_frame,
            text="Le recadrage ROI et les paramètres du filtre viennent de la configuration du modèle.",
            wraplength=800,
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        ttk.Checkbutton(
            prep_frame,
            text="Découper chaque image en patches carrés",
            variable=self.patch_enabled,
        ).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Label(prep_frame, text="Nombre de patches :").grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Spinbox(prep_frame, from_=1, to=500, textvariable=self.patch_count, width=8).grid(
            row=2, column=1, sticky="w", padx=(8, 18), pady=(8, 0)
        )
        ttk.Label(prep_frame, text="Côté du patch (px) :").grid(row=2, column=2, sticky="w", pady=(8, 0))
        ttk.Spinbox(prep_frame, from_=32, to=4096, increment=32, textvariable=self.patch_size, width=8).grid(
            row=2, column=3, sticky="w", padx=(8, 0), pady=(8, 0)
        )

        ttk.Label(
            self,
            text=("Mode expérimental : le code original de calcul des mesures d’entraînement n’est pas présent. "
                  "Les mesures sont reconstruites à partir des noms de variables des modèles."),
            wraplength=850,
            foreground="gray",
        ).pack(anchor="w", pady=(0, 10))
        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=(0, 8))
        self.predict_button = ttk.Button(actions, text="Prédire classe, ordre et famille", command=self.predict)
        self.predict_button.pack(side="left")
        ttk.Label(actions, textvariable=self.status).pack(side="left", padx=(12, 0))

        result_frame = ttk.LabelFrame(self, text="Résultat", padding=12)
        result_frame.pack(fill="x", pady=(6, 0))
        ttk.Label(result_frame, textvariable=self.result, justify="left", wraplength=850).pack(anchor="w")

    def _browse_model(self):
        path = filedialog.askdirectory(title="Sélectionner le dossier du modèle")
        if path:
            self.model_dir.set(path)
            self._load_config()

    def _browse_images(self):
        paths = filedialog.askopenfilenames(
            title="Sélectionner une ou plusieurs images micro du même individu",
            filetypes=[("Images", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"), ("Tous les fichiers", "*.*")],
        )
        if paths:
            self.image_paths = list(paths)
            self.image_summary.set(f"{len(self.image_paths)} image(s) sélectionnée(s).")

    def _config_path(self):
        return Path(self.model_dir.get().strip()) / "inference_config.json"

    def _load_config(self):
        path = self._config_path()
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            patch = config.get("patch_extraction", {})
            self.patch_enabled.set(bool(patch.get("enabled", False)))
            self.patch_count.set(int(patch.get("patch_count", 24)))
            self.patch_size.set(int(patch.get("patch_width", 256)))
            self.status.set(f"Configuration chargée : {path.parent.name}")
        except Exception as exc:
            self.status.set("Configuration non chargée.")
            messagebox.showerror("Configuration du modèle", str(exc))

    def _save_config(self):
        path = self._config_path()
        config = json.loads(path.read_text(encoding="utf-8"))
        size = int(self.patch_size.get())
        config.setdefault("patch_extraction", {}).update({
            "enabled": bool(self.patch_enabled.get()),
            "patch_width": size,
            "patch_height": size,
            "patch_count": int(self.patch_count.get()),
        })
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return config

    def predict(self):
        if self.busy:
            return
        model_dir = Path(self.model_dir.get().strip())
        if not model_dir.is_dir():
            messagebox.showerror("Modèle invalide", "Sélectionnez un dossier de modèle valide.")
            return
        if not self.image_paths:
            messagebox.showwarning("Images requises", "Sélectionnez les images d’un même individu.")
            return
        try:
            config = self._save_config()
            prefix = config.get("model_files_prefix", config["model"])
            files = {level: model_dir / f"{prefix}_{level}.joblib" for level in self.LEVELS}
            missing = [str(path) for path in files.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError("Fichiers de modèle manquants :\n" + "\n".join(missing))
        except Exception as exc:
            messagebox.showerror("Configuration du modèle", str(exc))
            return

        self.busy = True
        self.predict_button.configure(state="disabled")
        self.status.set("Chargement des modèles et calcul des mesures…")
        self.result.set("Prédiction en cours…")
        Thread(
            target=self._worker,
            args=(self.image_paths[:], files, config),
            daemon=True,
        ).start()

    def _worker(self, paths, files, config):
        try:
            import joblib
            from core.identification import predict_individual
            bundles = {level: joblib.load(path) for level, path in files.items()}
            results, details = predict_individual(paths, bundles, config)
            self.events.put(("success", results, details))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                self.busy = False
                self.predict_button.configure(state="normal")
                if event[0] == "success":
                    _, results, details = event
                    lines = [f"{level.capitalize()} : {label} ({details[level]['confidence']:.0%})"
                             for level, label in results.items()]
                    self.result.set("\n".join(lines))
                    self.status.set("Prédiction terminée — résultat expérimental.")
                    self.log.write("Identification terminée (mesures reconstruites).")
                else:
                    self.status.set("Échec de la prédiction.")
                    self.result.set(event[1])
                    self.log.write(f"Échec de l’identification : {event[1]}", "ERROR")
                    messagebox.showerror("Erreur de prédiction", event[1])
        except Empty:
            pass
