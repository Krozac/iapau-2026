import tkinter as tk
from tkinter import ttk, filedialog


class SettingsPanel(ttk.LabelFrame):

    def __init__(self, parent):
        super().__init__(
            parent,
            text="Processing settings",
            padding=15,
        )

        self.input_dir = tk.StringVar()
        self.config_path = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.experiment = tk.StringVar(
            value="gabor_lbp_v001"
        )
        self.recursive = tk.BooleanVar(value=True)

        self._build()

    def _build(self):

        self.columnconfigure(1, weight=1)

        # Input directory
        ttk.Label(
            self,
            text="Input dataset:",
        ).grid(row=0, column=0, sticky="w", pady=5)

        ttk.Entry(
            self,
            textvariable=self.input_dir,
        ).grid(row=0, column=1, sticky="ew", padx=8)

        ttk.Button(
            self,
            text="Browse",
            command=self._browse_input,
        ).grid(row=0, column=2)

        # Configuration
        ttk.Label(
            self,
            text="Filter configuration:",
        ).grid(row=1, column=0, sticky="w", pady=5)

        ttk.Entry(
            self,
            textvariable=self.config_path,
        ).grid(row=1, column=1, sticky="ew", padx=8)

        ttk.Button(
            self,
            text="Browse",
            command=self._browse_config,
        ).grid(row=1, column=2)

        # Output directory
        ttk.Label(
            self,
            text="Output directory:",
        ).grid(row=2, column=0, sticky="w", pady=5)

        ttk.Entry(
            self,
            textvariable=self.output_dir,
        ).grid(row=2, column=1, sticky="ew", padx=8)

        ttk.Button(
            self,
            text="Browse",
            command=self._browse_output,
        ).grid(row=2, column=2)

        # Experiment
        ttk.Label(
            self,
            text="Experiment name:",
        ).grid(row=3, column=0, sticky="w", pady=5)

        ttk.Entry(
            self,
            textvariable=self.experiment,
        ).grid(row=3, column=1, sticky="ew", padx=8)

        # Recursive
        ttk.Checkbutton(
            self,
            text="Include subdirectories",
            variable=self.recursive,
        ).grid(
            row=4,
            column=1,
            sticky="w",
            pady=(10, 0),
        )

    def _browse_input(self):
        path = filedialog.askdirectory(
            title="Select input dataset"
        )

        if path:
            self.input_dir.set(path)

    def _browse_config(self):
        path = filedialog.askopenfilename(
            title="Select filter configuration",
            filetypes=[
                ("YAML files", "*.yaml *.yml"),
                ("All files", "*.*"),
            ],
        )

        if path:
            self.config_path.set(path)

    def _browse_output(self):
        path = filedialog.askdirectory(
            title="Select output directory"
        )

        if path:
            self.output_dir.set(path)

    def get_settings(self):
        return {
            "input_dir": self.input_dir.get().strip(),
            "config_path": self.config_path.get().strip(),
            "output_dir": self.output_dir.get().strip(),
            "experiment": self.experiment.get().strip(),
            "recursive": self.recursive.get(),
        }