import tkinter as tk
from tkinter import ttk


FILTERS = {
    "micro": {
        "Gabor": {
            "description": "Directional texture responses at multiple frequencies and orientations.",
            "parameters": {
                "frequencies": ("0.05, 0.15, 0.25", "text"),
                "orientations": ("0, 0.785398, 1.570796, 2.356194", "text"),
                "color_mode": ("grayscale", "choice:grayscale,channels"),
                "storage_dtype": ("uint8", "choice:uint8,float16,float32"),
            },
        },
        "LBP": {
            "description": "Local binary texture patterns.",
            "parameters": {
                "points": ("8", "int"),
                "radius": ("1", "float"),
                "method": ("uniform", "choice:default,ror,uniform,nri_uniform"),
            },
        },
        "Structure Tensor": {
            "description": "Local orientation, coherence and gradient energy.",
            "parameters": {
                "sigma": ("1.0", "float"),
                "storage_dtype": ("uint8", "choice:uint8,float16,float32"),
            },
        },
        "Laws": {
            "description": "Local texture energy using 5x5 Laws masks.",
            "parameters": {
                "window_size": ("15", "int"),
                "remove_mean": ("true", "choice:true,false"),
                "storage_dtype": ("uint8", "choice:uint8,float16,float32"),
            },
        },
    },
    "macro": {
        "Iridescence descriptors": {
            "description": "Not implemented yet; reserved for multi-angle colour and reflectance analysis.",
            "parameters": {},
        },
        "Normal-map estimation": {
            "description": "Not implemented yet; requires a complete reflectance series.",
            "parameters": {},
        },
    },
}


class FiltersPage(ttk.Frame):
    def __init__(self, parent, state, log):
        super().__init__(parent, padding=16)
        self.state = state
        self.log = log
        self.variables = {"micro": {}, "macro": {}}
        self.parameter_vars = {"micro": {}, "macro": {}}
        self._build()

    def _build(self):
        intro = ttk.Label(
            self,
            text="Choose algorithms and adjust their parameters. Available filters depend on the image modality.",
            wraplength=850,
        )
        intro.pack(anchor="w", pady=(0, 6))
        ttk.Label(
            self,
            text=("Storage precision applies to continuous-valued filter outputs. "
                  "uint8 is quantized and lossy (smallest); float16 uses less space "
                  "with reduced precision; float32 preserves full computed precision. "
                  "LBP remains lossless uint8 when its codes fit."),
            foreground="#9a5b00", wraplength=850,
        ).pack(anchor="w", pady=(0, 12))

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)

        for modality, title in (("micro", "Microstructure"), ("macro", "Reflectance / Macro")):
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

        for name, definition in FILTERS[modality].items():
            card = ttk.LabelFrame(content, text=name, padding=10)
            card.pack(fill="x", pady=6, padx=4)

            selected = tk.BooleanVar(value=False)
            self.variables[modality][name] = selected
            ttk.Checkbutton(
                card, text="Enable filter", variable=selected,
                command=lambda m=modality, n=name: self._selection_changed(m, n),
            ).grid(row=0, column=0, sticky="w")

            ttk.Label(
                card, text=definition["description"], foreground="gray",
                wraplength=760,
            ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(2, 8))

            self.parameter_vars[modality][name] = {}
            row = 2
            for parameter, (default, kind) in definition["parameters"].items():
                variable = tk.StringVar(value=default)
                self.parameter_vars[modality][name][parameter] = (variable, kind)
                ttk.Label(card, text=parameter).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)

                if kind.startswith("choice:"):
                    values = kind.split(":", 1)[1].split(",")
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
            f"{'Enabled' if enabled else 'Disabled'} {name} ({modality})."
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
