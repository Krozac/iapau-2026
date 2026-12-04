import tkinter as tk
from tkinter import ttk


class BrowsePage(ttk.Frame):
    def __init__(self, parent, state, log, on_selection_changed):
        super().__init__(parent, padding=12)
        self.state = state
        self.log = log
        self.on_selection_changed = on_selection_changed
        self._records_by_iid = {}
        self._build()

    def _build(self):
        filters = ttk.LabelFrame(self, text="Catalogue filters", padding=10)
        filters.pack(fill="x", pady=(0, 10))

        self.modality = tk.StringVar(value="all")
        self.lot = tk.StringVar(value="all")
        self.individual = tk.StringVar(value="all")
        self.magnification = tk.StringVar(value="all")
        self.illumination_angle = tk.StringVar(value="all")
        self.exposure_time = tk.StringVar(value="all")

        fields = [
            ("Modality", self.modality, ["all", "micro", "macro"]),
            ("Lot", self.lot, ["all"]),
            ("Individual", self.individual, ["all"]),
            ("Magnification", self.magnification, ["all"]),
            ("Illumination", self.illumination_angle, ["all"]),
            ("Shutter speed", self.exposure_time, ["all"]),
        ]
        self.combos = {}
        for col, (label, variable, values) in enumerate(fields):
            ttk.Label(filters, text=label).grid(row=0, column=col, sticky="w", padx=5)
            combo = ttk.Combobox(
                filters, textvariable=variable, values=values,
                state="readonly", width=16,
            )
            combo.grid(row=1, column=col, sticky="ew", padx=5, pady=(3, 0))
            combo.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
            self.combos[label] = combo

        ttk.Button(filters, text="Reset filters",
                   command=self.reset_filters).grid(row=1, column=6, padx=8)

        table_frame = ttk.Frame(self)
        table_frame.pack(fill="both", expand=True)

        columns = ("filename", "modality", "lot", "individual", "piece", "acquisition", "angle", "exposure")
        self.tree = ttk.Treeview(
            table_frame, columns=columns, show="headings", selectmode="extended"
        )
        headings = {
            "filename": "Image",
            "modality": "Type",
            "lot": "Lot",
            "individual": "Individual",
            "piece": "Piece",
            "acquisition": "Magnification",
            "angle": "Illumination",
            "exposure": "Shutter speed",
        }
        widths = {
            "filename": 230, "modality": 75, "lot": 55,
            "individual": 95, "piece": 60, "acquisition": 115, "angle": 100, "exposure": 100,
        }
        for col in columns:
            self.tree.heading(col, text=headings[col])
            self.tree.column(col, width=widths[col], anchor="w")

        yscroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", pady=(10, 0))
        self.selection_text = tk.StringVar(value="0 images selected")
        ttk.Label(bottom, textvariable=self.selection_text).pack(side="left")
        ttk.Button(bottom, text="Select all visible",
                   command=self.select_all_visible).pack(side="right", padx=4)
        ttk.Button(bottom, text="Clear selection",
                   command=self.clear_selection).pack(side="right")

        self.tree.bind("<<TreeviewSelect>>", self._selection_changed)

    @staticmethod
    def _exposure_sort_key(value):
        try:
            numerator, denominator = value.split("/", 1)
            return float(numerator) / float(denominator)
        except (ValueError, AttributeError):
            try:
                return float(value)
            except (ValueError, TypeError):
                return float("inf")

    def set_dataset(self):
        self._populate_filter_values()
        self.refresh()

    def _populate_filter_values(self):
        dataset = self.state.dataset
        if dataset is None:
            return
        lots = sorted({str(r.lot) for r in dataset.records}, key=int)
        individuals = sorted({r.individual_id for r in dataset.records})
        mags = sorted({r.magnification for r in dataset.micro_images if r.magnification})
        angles = sorted({r.illumination_angle for r in dataset.macro_images if r.illumination_angle is not None})
        exposures = sorted({r.exposure_time for r in dataset.records if r.exposure_time}, key=self._exposure_sort_key)
        self.combos["Lot"]["values"] = ["all"] + lots
        self.combos["Individual"]["values"] = ["all"] + individuals
        self.combos["Magnification"]["values"] = ["all"] + mags
        self.combos["Illumination"]["values"] = ["all"] + [f"{a:g}" for a in angles]
        self.combos["Shutter speed"]["values"] = ["all"] + exposures

        self.lot.set("all")
        self.individual.set("all")
        self.magnification.set("all")
        self.illumination_angle.set("all")
        self.exposure_time.set("all")

    def _filtered_records(self):
        if self.state.dataset is None:
            return []

        records = self.state.dataset.records
        if self.modality.get() != "all":
            records = [r for r in records if r.modality.value == self.modality.get()]
        if self.lot.get() != "all":
            records = [r for r in records if str(r.lot) == self.lot.get()]
        if self.individual.get() != "all":
            records = [r for r in records if r.individual_id == self.individual.get()]
        if self.magnification.get() != "all":
            records = [r for r in records if r.magnification == self.magnification.get()]
        if self.illumination_angle.get() != "all":
            angle = float(self.illumination_angle.get())
            records = [r for r in records if r.illumination_angle == angle]
        if self.exposure_time.get() != "all":
            records = [r for r in records if r.exposure_time == self.exposure_time.get()]
        return records

    def refresh(self):
        current_selected = list(self.state.selected_records)
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self._records_by_iid.clear()

        for index, record in enumerate(self._filtered_records()):
            iid = str(index)
            acquisition = record.magnification or "—"
            angle = f"{record.illumination_angle:g}°" if record.illumination_angle is not None else "—"
            self.tree.insert(
                "", "end", iid=iid,
                values=(
                    record.filename, record.modality.value, record.lot,
                    record.individual_id, record.piece or "—", acquisition, angle, record.exposure_time or "—",
                ),
            )
            self._records_by_iid[iid] = record

        # Preserve selection only for records still visible.
        visible_iids = [
            iid for iid, record in self._records_by_iid.items()
            if record in current_selected
        ]
        if visible_iids:
            self.tree.selection_set(visible_iids)
        self._update_selection()

    def _selection_changed(self, _event=None):
        self._update_selection()

    def _update_selection(self):
        records = [
            self._records_by_iid[iid]
            for iid in self.tree.selection()
            if iid in self._records_by_iid
        ]
        # Keep selections from other modality/filter views too.
        visible = list(self._records_by_iid.values())
        retained = [r for r in self.state.selected_records if r not in visible]
        self.state.selected_records = retained + records
        self.selection_text.set(f"{len(self.state.selected_records)} images selected")
        self.on_selection_changed()

    def select_all_visible(self):
        self.tree.selection_set(self.tree.get_children())
        self._update_selection()

    def clear_selection(self):
        self.tree.selection_remove(self.tree.selection())
        self._update_selection()

    def reset_filters(self):
        self.modality.set("all")
        self.lot.set("all")
        self.individual.set("all")
        self.magnification.set("all")
        self.illumination_angle.set("all")
        self.exposure_time.set("all")
        self.refresh()
