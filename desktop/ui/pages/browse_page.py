import tkinter as tk
from tkinter import ttk


class BrowsePage(ttk.Frame):
    def __init__(self, parent, state, log, on_selection_changed):
        super().__init__(parent, padding=12)
        self.state = state
        self.log = log
        self.on_selection_changed = on_selection_changed
        self._records_by_iid = {}
        self._render_generation = 0
        self._selection_generation = 0
        self._render_records = []
        self._render_selected_ids = set()
        self._rendering = False
        self._selection_operation = False
        self._build()

    def _build(self):
        filters = ttk.LabelFrame(self, text="Filtres du catalogue", padding=10)
        filters.pack(fill="x", pady=(0, 10))

        self.modality = tk.StringVar(value="Tous")
        self.lot = tk.StringVar(value="Tous")
        self.individual = tk.StringVar(value="Tous")
        self.magnification = tk.StringVar(value="Tous")
        self.illumination_angle = tk.StringVar(value="Tous")
        self.exposure_time = tk.StringVar(value="Tous")

        fields = [
            ("Type", self.modality, ["Tous", "Micro", "Macro"]),
            ("Lot", self.lot, ["Tous"]),
            ("Individu", self.individual, ["Tous"]),
            ("Grossissement", self.magnification, ["Tous"]),
            ("Éclairage", self.illumination_angle, ["Tous"]),
            ("Temps de pose", self.exposure_time, ["Tous"]),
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

        ttk.Button(filters, text="Réinitialiser les filtres",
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
            "individual": "Individu",
            "piece": "Pièce",
            "acquisition": "Grossissement",
            "angle": "Éclairage",
            "exposure": "Temps de pose",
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
        self.selection_text = tk.StringVar(value="0 image sélectionnée")
        ttk.Label(bottom, textvariable=self.selection_text).pack(side="left")
        self.select_all_button = ttk.Button(
            bottom, text="Tout sélectionner", command=self.select_all_visible,
        )
        self.select_all_button.pack(side="right", padx=4)
        self.clear_selection_button = ttk.Button(
            bottom, text="Effacer la sélection", command=self.clear_selection,
        )
        self.clear_selection_button.pack(side="right")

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
        self.combos["Lot"]["values"] = ["Tous"] + lots
        self.combos["Individu"]["values"] = ["Tous"] + individuals
        self.combos["Grossissement"]["values"] = ["Tous"] + mags
        self.combos["Éclairage"]["values"] = ["Tous"] + [f"{a:g}" for a in angles]
        self.combos["Temps de pose"]["values"] = ["Tous"] + exposures

        self.lot.set("Tous")
        self.individual.set("Tous")
        self.magnification.set("Tous")
        self.illumination_angle.set("Tous")
        self.exposure_time.set("Tous")

    def _filtered_records(self):
        if self.state.dataset is None:
            return []

        modality = self.modality.get().lower()
        lot = self.lot.get()
        individual = self.individual.get()
        magnification = self.magnification.get()
        angle = None if self.illumination_angle.get() == "Tous" else float(self.illumination_angle.get())
        exposure = self.exposure_time.get()
        return [
            record for record in self.state.dataset.records
            if (modality == "tous" or record.modality.value == modality)
            and (lot == "Tous" or str(record.lot) == lot)
            and (individual == "Tous" or record.individual_id == individual)
            and (magnification == "Tous" or record.magnification == magnification)
            and (angle is None or record.illumination_angle == angle)
            and (exposure == "Tous" or record.exposure_time == exposure)
        ]

    def refresh(self):
        self._render_generation += 1
        generation = self._render_generation
        self._selection_generation += 1
        self._selection_operation = False
        self._rendering = True
        self.select_all_button.configure(state="disabled")
        self.clear_selection_button.configure(state="disabled")
        self._render_selected_ids = {id(record) for record in self.state.selected_records}
        self._render_records = self._filtered_records()
        old_rows = self.tree.get_children()
        self._records_by_iid.clear()
        self._delete_rows_chunk(generation, old_rows, 0)

    def _delete_rows_chunk(self, generation, rows, position):
        if generation != self._render_generation:
            return
        chunk = rows[position:position + 1500]
        if chunk:
            self.tree.delete(*chunk)
            self.after(1, self._delete_rows_chunk, generation, rows, position + len(chunk))
            return
        self._insert_rows_chunk(generation, 0)

    def _insert_rows_chunk(self, generation, position):
        if generation != self._render_generation:
            return
        end = min(position + 400, len(self._render_records))
        for index in range(position, end):
            record = self._render_records[index]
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
        if end < len(self._render_records):
            self.selection_text.set(
                f"Affichage du catalogue : {end}/{len(self._render_records)} images"
            )
            self.after(1, self._insert_rows_chunk, generation, end)
            return
        selected_iids = [
            str(index) for index, record in enumerate(self._render_records)
            if id(record) in self._render_selected_ids
        ]
        self._apply_tree_selection_chunk(generation, selected_iids, 0)

    def _apply_tree_selection_chunk(self, generation, iids, position):
        if generation != self._render_generation:
            return
        chunk = iids[position:position + 1000]
        if chunk:
            self.tree.selection_add(*chunk)
            self._selection_operation = True
            self.after(1, self._apply_tree_selection_chunk, generation, iids,
                       position + len(chunk))
            return
        self._selection_operation = False
        self._rendering = False
        self.select_all_button.configure(state="normal")
        self.clear_selection_button.configure(state="normal")
        self._update_selection()

    def _selection_changed(self, _event=None):
        if self._rendering or self._selection_operation:
            return
        self._update_selection()

    def _update_selection(self):
        records = [
            self._records_by_iid[iid]
            for iid in self.tree.selection()
            if iid in self._records_by_iid
        ]
        # Keep selections from other modality/filter views too.
        visible_ids = {id(record) for record in self._records_by_iid.values()}
        retained = [r for r in self.state.selected_records if id(r) not in visible_ids]
        self.state.selected_records = retained + records
        self._publish_selection()

    def _publish_selection(self):
        self.selection_text.set(f"{len(self.state.selected_records)} images sélectionnées")
        self.on_selection_changed()

    def select_all_visible(self):
        if self._rendering or self._selection_operation:
            return
        visible = list(self._records_by_iid.values())
        visible_ids = {id(record) for record in visible}
        retained = [record for record in self.state.selected_records if id(record) not in visible_ids]
        self.state.selected_records = retained + visible
        self._publish_selection()
        self._selection_generation += 1
        self._selection_operation = True
        self._apply_bulk_selection_chunk(
            self._selection_generation, list(self._records_by_iid), 0, "add",
        )

    def _apply_bulk_selection_chunk(self, generation, iids, position, operation):
        if generation != self._selection_generation:
            return
        chunk = iids[position:position + 1000]
        if chunk:
            if operation == "add":
                self.tree.selection_add(*chunk)
            else:
                self.tree.selection_remove(*chunk)
            self.after(1, self._apply_bulk_selection_chunk, generation, iids,
                       position + len(chunk), operation)
            return
        self._selection_operation = False
        self._update_selection()

    def clear_selection(self):
        if self._rendering or self._selection_operation:
            return
        visible_ids = {id(record) for record in self._records_by_iid.values()}
        self.state.selected_records = [
            record for record in self.state.selected_records
            if id(record) not in visible_ids
        ]
        self._publish_selection()
        self._selection_generation += 1
        self._selection_operation = True
        self._apply_bulk_selection_chunk(
            self._selection_generation, list(self._records_by_iid), 0, "remove",
        )

    def reset_filters(self):
        self.modality.set("Tous")
        self.lot.set("Tous")
        self.individual.set("Tous")
        self.magnification.set("Tous")
        self.illumination_angle.set("Tous")
        self.exposure_time.set("Tous")
        self.refresh()
