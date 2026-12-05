import tkinter as tk
from tkinter import ttk


FILTERS = {
    "micro": {
        "Gabor": {
            "description": "Mesure les textures orientées a plusieurs fréquences et angles.",
            "parameters": {
                "frequencies": ("0.05, 0.15, 0.25", "text"),
                "orientations": ("0, 0.785398, 1.570796, 2.356194", "text"),
                "color_mode": ("grayscale", "choice:grayscale,channels"),
                "storage_dtype": ("uint8", "choice:uint8,float16,float32"),
            },
        },
        "LBP": {
            "description": "Repère les motifs locaux en comparant chaque pixel a ses voisins.",
            "parameters": {
                "points": ("8", "int"), "radius": ("1", "float"),
                "method": ("uniform", "choice:default,ror,uniform,nri_uniform"),
            },
        },
        "Tenseur de structure": {
            "description": "Isole l’orientation locale, la cohérence et l’intensité des variations.",
            "parameters": {"sigma": ("1.0", "float"), "storage_dtype": ("uint8", "choice:uint8,float16,float32")},
        },
        "Lois de Laws": {
            "description": "Mesure l’énergie et les motifs de texture avec des masques 5 x 5.",
            "parameters": {
                "window_size": ("15", "int"), "remove_mean": ("true", "choice:true,false"),
                "storage_dtype": ("uint8", "choice:uint8,float16,float32"),
            },
        },
    },
    "macro": {
        "Descripteurs d'iridescence": {"description": "Calcule, par pixel et par canal RGB, la moyenne, la variation et la modulation colorimétrique selon les angles d’éclairage.", "parameters": {}},
        "Estimation de la carte des normales": {"description": "Estime une normale dans le plan commun d’éclairage. Hypothèse : réponse lambertienne et angles d’incidence correctement renseignés ; la composante perpendiculaire au plan est supposée nulle.", "parameters": {}},
    },
}


class FiltersPage(ttk.Frame):
    def __init__(self, parent, state, log):
        super().__init__(parent, padding=16)
        self.state = state
        self.log = log
        self.variables = {"micro": {}, "macro": {}}
        self.parameter_vars = {"micro": {}, "macro": {}}
        self.scroll_areas = []
        self._build()

    def _build(self):
        intro = ttk.Label(
            self,
            text="Choisissez les filtres et réglez leurs paramètres. Les filtres disponibles dépendent du type d’image.",
            wraplength=850,
        )
        intro.pack(anchor="w", pady=(0, 6))
        ttk.Label(
            self,
            text=("La précision de stockage concerne les résultats continus. "
                  "uint8 est quantifié avec perte (taille réduite) ; float16 prend moins de place "
                  "avec une précision réduite ; float32 conserve toute la précision des calculs. "
                  "LBP reste stocké sans perte en uint8 lorsque ses valeurs le permettent."),
            foreground="#9a5b00", wraplength=850,
        ).pack(anchor="w", pady=(0, 12))

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)

        for modality, title in (("micro", "Microstructure"), ("macro", "Réflectance / Macro")):
            page = ttk.Frame(self.notebook, padding=12)
            self.notebook.add(page, text=title)
            self._build_filter_group(page, modality)

    def _build_filter_group(self, parent, modality):
        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        content = ttk.Frame(canvas)
        content.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.scroll_areas.append((canvas, content, scrollbar))

        for name, definition in FILTERS[modality].items():
            card = ttk.LabelFrame(content, text=name, padding=10)
            card.pack(fill="x", pady=6, padx=4)

            selected = tk.BooleanVar(value=False)
            self.variables[modality][name] = selected
            ttk.Checkbutton(
                card, text="Activer ce filtre", variable=selected,
                command=lambda m=modality, n=name: self._selection_changed(m, n),
            ).grid(row=0, column=0, sticky="w")

            ttk.Label(
                card, text=definition["description"], foreground="gray",
                wraplength=760,
            ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(2, 8))

            self.parameter_vars[modality][name] = {}
            row = 2
            for parameter, (default, kind) in definition["parameters"].items():
                labels = {"frequencies": "Fréquences", "orientations": "Orientations", "color_mode": "Mode colorimétrique", "storage_dtype": "Précision de stockage", "points": "Nombre de points", "radius": "Rayon", "method": "Méthode", "sigma": "Lissage (sigma)", "window_size": "Taille de la fenêtre", "remove_mean": "Retirer la moyenne"}
                choices = {"grayscale": "Niveaux de gris", "channels": "Canaux couleur", "default": "Standard", "ror": "Invariant par rotation", "uniform": "Uniforme", "nri_uniform": "Uniforme non invariant", "true": "Oui", "false": "Non"}
                variable = tk.StringVar(value=choices.get(default, default))
                self.parameter_vars[modality][name][parameter] = (variable, kind)
                ttk.Label(card, text=labels.get(parameter, parameter)).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)

                if kind.startswith("choice:"):
                    values = [choices.get(value, value) for value in kind.split(":", 1)[1].split(",")]
                    widget = ttk.Combobox(
                        card, textvariable=variable, values=values,
                        state="readonly", width=24,
                    )
                else:
                    widget = ttk.Entry(card, textvariable=variable, width=27)
                widget.grid(row=row, column=1, sticky="w", pady=3)
                row += 1

    def _selection_changed(self, modality, name):
        enabled = self.variables[modality][name].get()
        self.log.write(
            f"{'Activé' if enabled else 'Désactivé'} {name} ({modality})."
        )

    def get_configuration(self):
        result = {"micro": {}, "macro": {}}
        for modality, filters in self.variables.items():
            for name, enabled_var in filters.items():
                if not enabled_var.get():
                    continue
                params = {}
                for key, (variable, kind) in self.parameter_vars[modality][name].items():
                    raw = variable.get().strip()
                    reverse_choices = {"Niveaux de gris": "grayscale", "Canaux couleur": "channels", "Standard": "default", "Invariant par rotation": "ror", "Uniforme": "uniform", "Uniforme non invariant": "nri_uniform", "Oui": "true", "Non": "false"}
                    raw = reverse_choices.get(raw, raw)
                    if kind == "int":
                        params[key] = int(raw)
                    elif kind == "float":
                        params[key] = float(raw)
                    elif kind.startswith("choice:"):
                        if raw in ("true", "false"):
                            params[key] = raw == "true"
                        else:
                            params[key] = raw
                    elif key in ("frequencies", "orientations"):
                        params[key] = [float(v.strip()) for v in raw.split(",") if v.strip()]
                    else:
                        params[key] = raw
                result[modality][name] = params
        return result

    def persist_configuration(self):
        self.state.selected_filters = self.get_configuration()
