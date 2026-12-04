"""Shared visual theme for the NACRE desktop interface."""
from tkinter import ttk


COLORS = {
    "background": "#F5F2ED",
    "surface": "#FFFEFC",
    "surface_alt": "#F0EDE7",
    "border": "#E3DED6",
    "text": "#303A43",
    "muted": "#74808A",
    "accent": "#79B6D1",
    "accent_dark": "#526F79",
    "accent_soft": "#E7F1F1",
    "success": "#548B78",
    "warning": "#B78345",
    "danger": "#B65F67",
}

FONT = "Segoe UI"


def apply_theme(root):
    root.configure(background=COLORS["background"])
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure(".", font=(FONT, 10), foreground=COLORS["text"])
    style.configure("TFrame", background=COLORS["background"])
    style.configure("Surface.TFrame", background=COLORS["surface"])
    style.configure("TLabel", background=COLORS["background"], foreground=COLORS["text"])
    style.configure("Muted.TLabel", background=COLORS["background"], foreground=COLORS["muted"])
    style.configure("Title.TLabel", font=(FONT, 20, "bold"), foreground=COLORS["text"])
    style.configure("Subtitle.TLabel", font=(FONT, 10), foreground=COLORS["muted"])
    style.configure("Section.TLabel", font=(FONT, 11, "bold"), foreground=COLORS["text"])

    style.configure(
        "TButton", padding=(12, 7), background=COLORS["surface_alt"],
        foreground=COLORS["text"], bordercolor=COLORS["border"],
    )
    style.map(
        "TButton",
        background=[("active", COLORS["accent_soft"]), ("disabled", COLORS["surface_alt"])],
        foreground=[("disabled", COLORS["muted"])],
    )
    style.configure(
        "Accent.TButton", padding=(14, 8), background=COLORS["accent_dark"],
        foreground="#FFFFFF", bordercolor=COLORS["accent_dark"],
        font=(FONT, 10, "bold"),
    )
    style.map("Accent.TButton", background=[("active", "#405D67"), ("disabled", "#AAB7B9")])

    style.configure("TEntry", padding=7, fieldbackground=COLORS["surface"], bordercolor=COLORS["border"])
    style.configure("TCombobox", padding=6, fieldbackground=COLORS["surface"], bordercolor=COLORS["border"])
    style.configure("TCheckbutton", background=COLORS["background"])
    style.configure("TLabelframe", background=COLORS["background"], bordercolor=COLORS["border"])
    style.configure("TLabelframe.Label", background=COLORS["background"], foreground=COLORS["accent_dark"], font=(FONT, 9, "bold"))
    style.configure("Treeview", background=COLORS["surface"], fieldbackground=COLORS["surface"], rowheight=29, bordercolor=COLORS["border"])
    style.configure("Treeview.Heading", background=COLORS["surface_alt"], foreground=COLORS["text"], font=(FONT, 9, "bold"), padding=7)
    style.map("Treeview", background=[("selected", COLORS["accent_soft"])], foreground=[("selected", COLORS["text"])])
    style.configure("TNotebook", background=COLORS["background"], borderwidth=0)
    style.configure("TProgressbar", troughcolor=COLORS["surface_alt"], background=COLORS["accent"])
    return style
