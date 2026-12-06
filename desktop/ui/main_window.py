import tkinter as tk
from pathlib import Path

from ui.app_state import AppState
from ui.log_panel import LogPanel
from ui.pages.dataset_page import DatasetPage
from ui.pages.browse_page import BrowsePage
from ui.pages.filters_page import FiltersPage
from ui.pages.analysis_page import AnalysisPage
from ui.pages.identification_page import IdentificationPage
from ui.theme import COLORS, FONT, apply_theme


class MainWindow:
    PAGES = (
        ("dataset", "Jeu de données"),
        ("browse", "Catalogue"),
        ("filters", "Filtres"),
        ("analysis", "Analyse"),
        ("identification", "Identification"),
    )

    NAV_ICONS = {
        "dataset": "database_icon.svg",
        "browse": "gallery_icon.svg",
        "filters": "filters_icon.svg",
        "analysis": "analyse_icon.svg",
        "identification": "identify_icon.svg",
    }

    def __init__(self, root):
        self.root = root
        self.root.title("NACRE — Analyse d'images")
        self.root.geometry("1180x850")
        self.root.minsize(940, 680)
        apply_theme(root)

        self.state = AppState()
        self._nav_buttons = {}
        self._current_page = None
        self._log_visible = True
        self._images = {}
        self._build()

    def _asset_image(self, filename, size):

        cache_key = (filename, size)
        if cache_key in self._images:
            return self._images[cache_key]
        path = Path(__file__).resolve().parents[1] / "assets" / "icons" / filename
        if not path.exists():
            return None
        try:
            import cairosvg
            png_data = cairosvg.svg2png(url=str(path), output_width=size, output_height=size)
            image = tk.PhotoImage(data=png_data)
            self._images[cache_key] = image
            return image
        except Exception:
            return None

    def _build(self):
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        shell = tk.Frame(self.root, bg=COLORS["background"])
        shell.grid(row=0, column=0, sticky="nsew")
        shell.grid_rowconfigure(2, weight=1)
        shell.grid_columnconfigure(0, weight=1)

        self._build_header(shell)
        self._build_navigation(shell)

        content = tk.Frame(shell, bg=COLORS["background"], padx=24, pady=18)
        content.grid(row=2, column=0, sticky="nsew")
        content.grid_rowconfigure(1, weight=1)
        content.grid_columnconfigure(0, weight=1)

        self.page_heading = tk.Label(
            content, text="Jeu de données", bg=COLORS["background"],
            fg=COLORS["text"], font=(FONT, 17, "bold"), anchor="w",
        )
        self.page_heading.grid(row=0, column=0, sticky="ew", pady=(0, 12))

        page_viewport = tk.Frame(content, bg=COLORS["background"])
        page_viewport.grid(row=1, column=0, sticky="nsew")
        page_viewport.grid_rowconfigure(0, weight=1)
        page_viewport.grid_columnconfigure(0, weight=1)
        self.page_canvas = tk.Canvas(
            page_viewport, bg=COLORS["background"], highlightthickness=0,
        )
        page_scrollbar = tk.Scrollbar(
            page_viewport, orient="vertical", command=self.page_canvas.yview,
        )
        self.page_canvas.configure(yscrollcommand=page_scrollbar.set)
        self.page_canvas.grid(row=0, column=0, sticky="nsew")
        page_scrollbar.grid(row=0, column=1, sticky="ns")
        self.page_scrollbar = page_scrollbar

        self.page_host = tk.Frame(self.page_canvas, bg=COLORS["background"])
        self._page_window = self.page_canvas.create_window(
            (0, 0), window=self.page_host, anchor="nw",
        )
        self.page_canvas.bind("<Configure>", self._resize_page_host)
        self.page_host.bind("<Configure>", self._update_page_scrollregion)
        self.page_host.grid_rowconfigure(0, weight=1)
        self.page_host.grid_columnconfigure(0, weight=1)

        self._build_log_area(shell)

        self.dataset_page = DatasetPage(self.page_host, self.state, self.log, self._dataset_loaded)
        self.browse_page = BrowsePage(self.page_host, self.state, self.log, self._selection_changed)
        self.filters_page = FiltersPage(self.page_host, self.state, self.log)
        self.analysis_page = AnalysisPage(
            self.page_host, self.state, self.log, self.filters_page.get_configuration,
        )
        self.identification_page = IdentificationPage(self.page_host, self.log)

        self._pages = {
            "dataset": self.dataset_page,
            "browse": self.browse_page,
            "filters": self.filters_page,
            "analysis": self.analysis_page,
            "identification": self.identification_page,
        }
        self.root.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.root.bind_all("<Button-4>", self._on_mousewheel_linux, add="+")
        self.root.bind_all("<Button-5>", self._on_mousewheel_linux, add="+")
        for page in self._pages.values():
            page.grid(row=0, column=0, sticky="nsew")

        self._show_page("dataset")

        self.log.write("NACRE Desktop initialisé.")
        self.log.write("Chargez un jeu de données pour alimenter le catalogue.")
        self._poll()

    def _build_header(self, parent):
        header = tk.Frame(parent, bg=COLORS["surface"], padx=24, pady=13,
                          highlightthickness=1, highlightbackground=COLORS["border"])
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(2, weight=1)

        logo = self._asset_image("nacre_logo.svg", 64)
        if logo:
            tk.Label(header, image=logo, bg=COLORS["surface"]).grid(
                row=0, column=0, sticky="w", padx=(0, 9)
            )
        tk.Label(
            header, text="NACRE", bg=COLORS["surface"], fg=COLORS["text"],
            font=(FONT, 21, "bold"),
        ).grid(row=0, column=1, sticky="w")

        tk.Label(
            header, text="Prétraitement d'images · Analyse de textures",
            bg=COLORS["surface"], fg=COLORS["muted"], font=(FONT, 10),
        ).grid(row=0, column=2, sticky="w", padx=(18, 0), pady=(7, 0))

        tk.Label(
            header, text="DATA CHALLENGE 2026", bg=COLORS["surface"],
            fg=COLORS["accent_dark"], font=(FONT, 8, "bold"),
        ).grid(row=0, column=3, sticky="e", padx=(12, 0))

    def _build_navigation(self, parent):
        nav = tk.Frame(parent, bg=COLORS["surface"], padx=20, pady=8,
                       highlightthickness=1, highlightbackground=COLORS["border"])
        nav.grid(row=1, column=0, sticky="ew")
        workflow_nav = tk.Frame(nav, bg=COLORS["surface"])
        workflow_nav.pack(side="left", fill="y")
        identification_nav = tk.Frame(nav, bg=COLORS["surface"])
        identification_nav.pack(side="right", fill="y")

        def add_button(parent_frame, key, label, side="left"):
            icon = self._asset_image(self.NAV_ICONS[key], 24)
            options = {}
            if icon is not None:
                options.update(image=icon, compound="left")
            button = tk.Button(
                parent_frame, text=label,
                command=lambda page=key: self._show_page(page),
                bg=COLORS["surface"], fg=COLORS["muted"], activebackground=COLORS["accent_soft"],
                activeforeground=COLORS["text"], relief="flat", bd=0, padx=15, pady=9,
                font=(FONT, 10), cursor="hand2", highlightthickness=0,
                **options,
            )
            button.pack(side=side, padx=(0, 5) if side == "left" else (5, 0))
            self._nav_buttons[key] = button

        for key, label in self.PAGES:
            if key != "identification":
                add_button(workflow_nav, key, label)

        tk.Frame(
            identification_nav, bg=COLORS["border"], width=1, height=34,
        ).pack(side="left", padx=(12, 14), pady=3)
        add_button(identification_nav, "identification", "Identification")

    def _build_log_area(self, parent):
        footer = tk.Frame(parent, bg=COLORS["background"], padx=24)
        footer.grid(row=3, column=0, sticky="ew", pady=(0, 14))
        footer.grid_columnconfigure(0, weight=1)

        bar = tk.Frame(footer, bg=COLORS["background"])
        bar.grid(row=0, column=0, sticky="ew")
        tk.Label(bar, text="JOURNAL D'APPLICATION", bg=COLORS["background"],
                 fg=COLORS["muted"], font=(FONT, 8, "bold")).pack(side="left")
        self.log_toggle = tk.Button(
            bar, text="Masquer  ▾", command=self._toggle_log,
            bg=COLORS["background"], fg=COLORS["accent_dark"], relief="flat",
            bd=0, padx=8, font=(FONT, 9), cursor="hand2",
        )
        self.log_toggle.pack(side="right")

        self.log_container = tk.Frame(footer, bg=COLORS["surface"],
                                      highlightthickness=1, highlightbackground=COLORS["border"])
        self.log_container.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.log = LogPanel(self.log_container, height=4)
        self.log.pack(fill="both", expand=True, padx=7, pady=7)

    def _toggle_log(self):
        self._log_visible = not self._log_visible
        if self._log_visible:
            self.log_container.grid()
            self.log_toggle.configure(text="Masquer  ▾")
        else:
            self.log_container.grid_remove()
            self.log_toggle.configure(text="Afficher  ▸")

    def _resize_page_host(self, event):
        self.page_canvas.itemconfigure(self._page_window, width=event.width)
        self.page_canvas.configure(scrollregion=self.page_canvas.bbox("all"))

    def _update_page_scrollregion(self, _event=None):
        self.page_canvas.configure(scrollregion=self.page_canvas.bbox("all"))

    @staticmethod
    def _is_descendant(widget, ancestor):
        while widget is not None:
            if widget is ancestor:
                return True
            widget = getattr(widget, "master", None)
        return False

    @staticmethod
    def _canvas_can_scroll(canvas, units):
        first, last = canvas.yview()
        if last - first >= 0.999:
            return False
        if units < 0 and first <= 0:
            return False
        if units > 0 and last >= 1:
            return False
        return True

    def _on_mousewheel(self, event):
        delta = event.delta
        if not delta:
            return None
        units = -int(delta / 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1)
        return self._route_mousewheel(event, units)

    def _on_mousewheel_linux(self, event):
        units = -1 if event.num == 4 else 1
        return self._route_mousewheel(event, units)

    def _route_mousewheel(self, event, units):
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        if widget is None:
            return None

        in_page = (
            self._is_descendant(widget, self.page_host)
            or self._is_descendant(widget, self.page_scrollbar)
        )
        if not in_page:
            return None

        if self._current_page == "filters":
            for canvas, content, scrollbar in self.filters_page.scroll_areas:
                inside_area = any(
                    self._is_descendant(widget, ancestor)
                    for ancestor in (canvas, content, scrollbar)
                )
                if inside_area and self._canvas_can_scroll(canvas, units):
                    canvas.yview_scroll(units, "units")
                    return "break"

        if self._canvas_can_scroll(self.page_canvas, units):
            self.page_canvas.yview_scroll(units, "units")
            return "break"
        return None

    def _show_page(self, page_key):
        if self._current_page == "filters":
            try:
                self.filters_page.get_configuration()
            except (ValueError, TypeError) as exc:
                self.log.write(f"Paramètres de filtre invalides : {exc}", "WARNING")

        page = self._pages[page_key]
        page.tkraise()
        self.page_canvas.yview_moveto(0)
        self._current_page = page_key
        labels = dict(self.PAGES)
        self.page_heading.configure(text=labels[page_key])

        for key, button in self._nav_buttons.items():
            active = key == page_key
            button.configure(
                bg=COLORS["accent_soft"] if active else COLORS["surface"],
                fg=COLORS["accent_dark"] if active else COLORS["muted"],
                font=(FONT, 10, "bold" if active else "normal"),
            )

        if page_key == "analysis":
            try:
                self.analysis_page.refresh()
            except (ValueError, TypeError) as exc:
                self.log.write(f"Impossible d'actualiser l'analyse : {exc}", "WARNING")

    def _dataset_loaded(self):
        self.browse_page.set_dataset()
        self._show_page("browse")
        self.log.write("Le catalogue est prêt.")

    def _selection_changed(self):
        self.analysis_page.refresh()

    def _poll(self):
        self.dataset_page.poll()
        self.analysis_page.poll()
        self.identification_page.poll()
        self.root.after(100, self._poll)
