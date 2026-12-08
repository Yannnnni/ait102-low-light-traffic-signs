"""AIT102 group project - interactive traffic sign demo.

The program loads the two trained checkpoints, shows one image at a time, lets
the user dim it, and prints both models' predictions side by side. A second tab
reads the evaluation CSV files and charts, so the demo and the report show the
same numbers.

Run it from the project folder:

    python main.py

Optional arguments:

    python main.py --image samples/14_original.png --brightness 70
    python main.py --self-test          (no window, checks the pipeline)

Sources for the ideas and code used in this file (the assignment asks for the
URL of anything that was taken or adapted from somewhere else):

    Tkinter widgets, grid and place geometry manager
        https://docs.python.org/3/library/tkinter.html
        https://tkdocs.com/tutorial/grid.html
    ttk styles, notebook, treeview
        https://docs.python.org/3/library/tkinter.ttk.html
    File dialogs and message boxes
        https://docs.python.org/3/library/dialog.html
    Pillow image helpers (exif_transpose, ImageEnhance, resize)
        https://pillow.readthedocs.io/en/stable/reference/ImageOps.html
        https://pillow.readthedocs.io/en/stable/reference/ImageEnhance.html
    Reading CSV files
        https://docs.python.org/3/library/csv.html
    Command line options
        https://docs.python.org/3/library/argparse.html
    Loading a saved Keras model
        https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageTk

from utils import IMAGE_SIZE, preprocess

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
SAMPLES_DIR = PROJECT_DIR / "samples"
CLASS_NAMES_PATH = PROJECT_DIR / "class_names.json"

BRIGHTNESS_MIN = 50
BRIGHTNESS_MAX = 100
BRIGHTNESS_STEP = 5
DEFAULT_BRIGHTNESS = 100
MEASURED_LEVELS = (100, 70, 50)  # the three brightness levels used in the evaluation
TOP_K = 3
PREVIEW_SIZE = (340, 340)
SAMPLE_NAME = re.compile(r"^(\d{2})_(?:original|preprocessed)\.png$", re.IGNORECASE)

COLORS = {
    "bg": "#eef2f7",
    "card": "#ffffff",
    "border": "#d7dfea",
    "ink": "#172033",
    "muted": "#64748b",
    "accent": "#2563eb",
    "track": "#e2e8f0",
    "header": "#0f172a",
    "header_muted": "#94a3b8",
    "ok": "#15803d",
    "bad": "#b91c1c",
}

FONT = "Segoe UI"
FONT_BOLD = "Segoe UI Semibold"


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def load_class_names(path: Path = CLASS_NAMES_PATH) -> dict[int, str]:
    """Return the 43 GTSRB class names stored in class_names.json."""
    import json

    with path.open(encoding="utf-8") as file:
        names = {int(key): value for key, value in json.load(file).items()}
    if set(names) != set(range(43)):
        raise ValueError(f"{path} must contain class IDs 0-42.")
    return names


def adjust_brightness(image: np.ndarray, percent: int) -> np.ndarray:
    """Multiply preprocessed [0, 1] pixels by the brightness factor.

    The two checkpoints were trained and evaluated with this same
    multiplication, so a picture shown at 50% here is the exact input that the
    rows in results/accuracy_summary.csv were measured on.
    """
    return image * np.float32(percent / 100)


def top_predictions(
    probabilities: np.ndarray, class_names: dict[int, str], k: int = TOP_K
) -> list[tuple[int, str, float]]:
    """Return the k most likely classes as (class ID, name, probability)."""
    order = np.argsort(probabilities)[::-1][:k]
    return [(int(i), class_names[int(i)], float(probabilities[i])) for i in order]


def ground_truth_from_filename(path: Path) -> int | None:
    """Read the class ID from the sample names such as 14_original.png."""
    match = SAMPLE_NAME.match(path.name)
    if match is None:
        return None
    class_id = int(match.group(1))
    return class_id if 0 <= class_id <= 42 else None


def load_model(path: Path):
    """Load one Keras checkpoint without its training configuration."""
    import tensorflow as tf

    return tf.keras.models.load_model(path, compile=False)


# --------------------------------------------------------------------------- #
# Widgets
# --------------------------------------------------------------------------- #
class ModelCard(tk.Frame):
    """One model: big top-1 label, confidence bar, verdict and a top-3 list."""

    def __init__(self, master, title: str, filename: str):
        super().__init__(
            master,
            bg=COLORS["card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        self.columnconfigure(0, weight=1)

        head = tk.Frame(self, bg=COLORS["card"])
        head.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 0))
        head.columnconfigure(0, weight=1)
        tk.Label(
            head, text=title, bg=COLORS["card"], fg=COLORS["ink"],
            font=(FONT_BOLD, 11), anchor="w",
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            head, text=filename, bg=COLORS["card"], fg=COLORS["muted"],
            font=(FONT, 8), anchor="e",
        ).grid(row=0, column=1, sticky="e")

        self.name_var = tk.StringVar(value="Waiting for an image")
        self.meta_var = tk.StringVar(value="")
        self.verdict_var = tk.StringVar(value="")

        tk.Label(
            self, textvariable=self.name_var, bg=COLORS["card"], fg=COLORS["ink"],
            font=(FONT_BOLD, 15), wraplength=300, justify="left", anchor="w",
        ).grid(row=1, column=0, sticky="ew", padx=14, pady=(10, 0))
        tk.Label(
            self, textvariable=self.meta_var, bg=COLORS["card"], fg=COLORS["muted"],
            font=(FONT, 9), anchor="w",
        ).grid(row=2, column=0, sticky="ew", padx=14, pady=(2, 8))

        self.bar = ttk.Progressbar(
            self, style="Confidence.Horizontal.TProgressbar",
            maximum=100.0, length=300,
        )
        self.bar.grid(row=3, column=0, sticky="ew", padx=14)

        tk.Label(
            self, textvariable=self.verdict_var, bg=COLORS["card"],
            font=(FONT_BOLD, 10), anchor="w",
        ).grid(row=4, column=0, sticky="ew", padx=14, pady=(8, 6))

        tk.Frame(self, bg=COLORS["border"], height=1).grid(
            row=5, column=0, sticky="ew", padx=14
        )
        tk.Label(
            self, text=f"Top {TOP_K}", bg=COLORS["card"], fg=COLORS["muted"],
            font=(FONT_BOLD, 9), anchor="w",
        ).grid(row=6, column=0, sticky="ew", padx=14, pady=(8, 4))

        self.rows: list[tuple[tk.Label, tk.Label, tk.Label]] = []
        for rank in range(TOP_K):
            row = tk.Frame(self, bg=COLORS["card"])
            row.grid(row=7 + rank, column=0, sticky="ew", padx=14, pady=1)
            row.columnconfigure(1, weight=1)
            rank_label = tk.Label(
                row, text=f"{rank + 1}", bg=COLORS["card"], fg=COLORS["muted"],
                font=(FONT, 9), width=2, anchor="w",
            )
            rank_label.grid(row=0, column=0, sticky="w")
            name_label = tk.Label(
                row, text="", bg=COLORS["card"], fg=COLORS["ink"],
                font=(FONT, 9), anchor="w",
            )
            name_label.grid(row=0, column=1, sticky="w")
            pct_label = tk.Label(
                row, text="", bg=COLORS["card"], fg=COLORS["muted"],
                font=(FONT, 9), anchor="e",
            )
            pct_label.grid(row=0, column=2, sticky="e")
            self.rows.append((rank_label, name_label, pct_label))

        self.grid_rowconfigure(7 + TOP_K, weight=1)
        self.footer_var = tk.StringVar(value="")
        tk.Label(
            self, textvariable=self.footer_var, bg=COLORS["card"], fg=COLORS["muted"],
            font=(FONT, 8), anchor="w", wraplength=300, justify="left",
        ).grid(row=8 + TOP_K, column=0, sticky="ew", padx=14, pady=(0, 12))

    def show_result(self, class_id, name, confidence, top, ground_truth):
        """Fill the card with one model's prediction."""
        self.name_var.set(name)
        self.meta_var.set(f"Class {class_id:02d}   ·   {confidence * 100:.1f}% confidence")
        self.bar["value"] = confidence * 100
        self._set_verdict(class_id, ground_truth)
        for (_, name_label, pct_label), (_, top_name, top_prob) in zip(self.rows, top):
            name_label.configure(text=top_name)
            pct_label.configure(text=f"{top_prob * 100:.1f}%")

    def _set_verdict(self, class_id: int, ground_truth: int | None) -> None:
        if ground_truth is None:
            self.verdict_var.set("No ground truth in this file name")
            self.verdict_label_color(COLORS["muted"])
        elif class_id == ground_truth:
            self.verdict_var.set("✓  Correct")
            self.verdict_label_color(COLORS["ok"])
        else:
            self.verdict_var.set(f"✗  Wrong  (true class {ground_truth:02d})")
            self.verdict_label_color(COLORS["bad"])

    def verdict_label_color(self, color: str) -> None:
        """Recolour the verdict line (tk.Label does not follow variables)."""
        for child in self.grid_slaves(row=4):
            child.configure(fg=color)

    def show_message(self, message: str) -> None:
        """Show a neutral message, for example while the models load."""
        self.name_var.set(message)
        self.meta_var.set("")
        self.verdict_var.set("")
        self.bar["value"] = 0
        self.footer_var.set("")
        for _, name_label, pct_label in self.rows:
            name_label.configure(text="")
            pct_label.configure(text="")

    def set_footer(self, text: str) -> None:
        """Show the measured accuracy for the current brightness."""
        self.footer_var.set(text)


class EvaluationPanel(tk.Frame):
    """Evaluation results: accuracy table, charts and error examples."""

    def __init__(self, master, class_names: dict[int, str]):
        super().__init__(master, bg=COLORS["bg"], padx=14, pady=10)
        self.class_names = class_names
        self._images: list[ImageTk.PhotoImage] = []
        self.columnconfigure(0, weight=1)

        tk.Label(
            self, text="Evaluation on the official GTSRB test set (12,622 images)",
            bg=COLORS["bg"], fg=COLORS["ink"], font=(FONT_BOLD, 12), anchor="w",
        ).grid(row=0, column=0, sticky="ew")
        tk.Label(
            self,
            text="Both models received identical 32×32 inputs; brightness is the same "
                 "multiplication the slider uses.",
            bg=COLORS["bg"], fg=COLORS["muted"], font=(FONT, 9), anchor="w",
        ).grid(row=1, column=0, sticky="ew", pady=(0, 8))

        self._build_table()
        self._build_charts()
        self._build_examples()

    def _build_table(self) -> None:
        columns = ("brightness", "baseline", "augmented", "difference", "images")
        self.table = ttk.Treeview(
            self, columns=columns, show="headings", height=3, selectmode="none"
        )
        headings = {
            "brightness": "Brightness",
            "baseline": "Baseline CNN",
            "augmented": "Brightness-Augmented CNN",
            "difference": "Difference (pp)",
            "images": "Images",
        }
        widths = {"brightness": 90, "baseline": 190, "augmented": 240, "difference": 120, "images": 80}
        for column in columns:
            self.table.heading(column, text=headings[column])
            self.table.column(column, width=widths[column], anchor="center", stretch=True)
        self.table.grid(row=2, column=0, sticky="ew")
        self.table.tag_configure("measured", background="#f8fafc")
        self._fill_table()

    def _fill_table(self) -> None:
        """Read the accuracy CSV and show the test rows."""
        path = RESULTS_DIR / "accuracy_summary.csv"
        if not path.is_file():
            return
        rows: dict[int, dict[str, float]] = {}
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("split") != "test":
                    continue
                level = int(row["brightness_pct"])
                entry = rows.setdefault(level, {"images": float(row["total"])})
                key = "baseline" if row["model"].startswith("Baseline") else "augmented"
                entry[key] = float(row["accuracy_pct"])
                entry["difference"] = float(row["difference_pp"])
        for level in MEASURED_LEVELS:
            entry = rows.get(level)
            if entry is None:
                continue
            self.table.insert("", "end", tags=("measured",), values=(
                f"{level}%",
                f"{entry.get('baseline', 0):.2f}%",
                f"{entry.get('augmented', 0):.2f}%",
                f"{entry.get('difference', 0):+.2f}",
                f"{int(entry['images']):,}",
            ))

    def _build_charts(self) -> None:
        strip = tk.Frame(self, bg=COLORS["bg"])
        strip.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        charts = (
            ("accuracy_comparison.png", "Accuracy by model"),
            ("brightness_accuracy.png", "Accuracy trend"),
            ("error_distribution.png", "Paired outcomes"),
        )
        for column, (filename, caption) in enumerate(charts):
            strip.columnconfigure(column, weight=1)
            self._add_thumbnail(strip, RESULTS_DIR / filename, caption, column, (300, 172))

    def _build_examples(self) -> None:
        box = tk.Frame(self, bg=COLORS["bg"])
        box.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        box.columnconfigure(0, weight=1)

        head = tk.Frame(box, bg=COLORS["bg"])
        head.grid(row=0, column=0, sticky="ew")
        tk.Label(
            head, text="Representative errors", bg=COLORS["bg"], fg=COLORS["ink"],
            font=(FONT_BOLD, 10), anchor="w",
        ).pack(side="left")
        self.level_var = tk.StringVar(value="50%")
        picker = ttk.Combobox(
            head, textvariable=self.level_var, values=[f"{l}%" for l in MEASURED_LEVELS],
            width=6, state="readonly",
        )
        picker.pack(side="left", padx=8)
        picker.bind("<<ComboboxSelected>>", lambda _event: self._fill_examples())

        self.examples_row = tk.Frame(box, bg=COLORS["bg"])
        self.examples_row.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self._fill_examples()

    def _fill_examples(self) -> None:
        for child in self.examples_row.winfo_children():
            child.destroy()
        level = self.level_var.get().rstrip("%")
        cases = (
            ("corrected_error.png", "Corrected error"),
            ("new_error.png", "New error"),
            ("both_wrong.png", "Both wrong"),
        )
        for column, (suffix, caption) in enumerate(cases):
            self.examples_row.columnconfigure(column, weight=1)
            self._add_thumbnail(
                self.examples_row, RESULTS_DIR / "error_examples" / f"{level}_{suffix}",
                caption, column, (200, 120),
            )

    def _add_thumbnail(self, parent, path: Path, caption: str, column: int, size) -> None:
        holder = tk.Frame(parent, bg=COLORS["card"], highlightbackground=COLORS["border"],
                          highlightthickness=1)
        holder.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0))
        if path.is_file():
            image = self._thumbnail(path, size)
            label = tk.Label(holder, image=image, bg=COLORS["card"], cursor="hand2")
            label.image = image
            label.pack(padx=4, pady=4)
            label.bind("<Button-1>", lambda _event, p=path: self._open_full(p))
        else:
            tk.Label(
                holder, text="image missing", bg=COLORS["card"], fg=COLORS["muted"],
                font=(FONT, 8), width=24, height=6,
            ).pack(padx=4, pady=4)
        tk.Label(
            holder, text=caption, bg=COLORS["card"], fg=COLORS["muted"], font=(FONT, 8),
        ).pack(pady=(0, 4))

    def _thumbnail(self, path: Path, size) -> ImageTk.PhotoImage:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        image.thumbnail(size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self._images.append(photo)
        return photo

    def _open_full(self, path: Path) -> None:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        image.thumbnail((980, 720), Image.Resampling.LANCZOS)
        window = tk.Toplevel(self)
        window.title(path.name)
        photo = ImageTk.PhotoImage(image)
        label = tk.Label(window, image=photo, bg=COLORS["card"])
        label.image = photo
        label.pack(padx=10, pady=10)


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
class DemoApp:
    """Main window: preview on the left, predictions or results on the right."""

    def __init__(self, root: tk.Tk, class_names: dict[int, str],
                 image: Path | None = None, brightness: int = DEFAULT_BRIGHTNESS):
        self.root = root
        self.class_names = class_names
        self.brightness = brightness
        self.image_path: Path | None = None
        self.preview_image: Image.Image | None = None
        self.models: list | None = None
        self.accuracy = self._read_accuracy()
        self._model_result: tuple[str, object] | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._refresh_job: str | None = None

        root.title("AIT102 · Low-Light Traffic Sign Recognition")
        root.configure(bg=COLORS["bg"])
        root.geometry("1360x860")
        root.minsize(1120, 760)

        self._configure_style()
        self._build_header()
        self._build_body()
        self._build_status()

        self._load_models_async()
        self._select_start_image(image)

    # -- layout ------------------------------------------------------------
    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Confidence.Horizontal.TProgressbar",
            troughcolor=COLORS["track"], background=COLORS["accent"],
            bordercolor=COLORS["track"], lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent"], thickness=8,
        )
        style.configure("TScale", background=COLORS["card"], troughcolor=COLORS["track"])
        style.configure("TButton", font=(FONT, 9), padding=(10, 5))
        style.configure("Accent.TButton", font=(FONT_BOLD, 9), padding=(10, 5))
        style.configure("TNotebook", background=COLORS["bg"], borderwidth=0, tabmargins=(0, 0, 4, 0))
        style.configure(
            "TNotebook.Tab", font=(FONT, 10), padding=(20, 8),
            background="#dbe3ef", foreground=COLORS["muted"], borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["card"])],
            foreground=[("selected", COLORS["accent"])],
            expand=[("selected", (0, 0, 0, 0))],
        )
        style.configure(
            "Treeview", font=(FONT, 9), rowheight=26, background=COLORS["card"],
            fieldbackground=COLORS["card"], borderwidth=0,
        )
        style.configure(
            "Treeview.Heading", font=(FONT_BOLD, 9), background="#f1f5f9",
            foreground=COLORS["ink"], relief="flat",
        )

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=COLORS["header"], height=78)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header, text="Low-Light Traffic Sign Recognition",
            bg=COLORS["header"], fg="#ffffff", font=(FONT_BOLD, 17), anchor="w",
        ).pack(anchor="w", padx=20, pady=(14, 0))
        tk.Label(
            header,
            text="GTSRB · Baseline CNN vs Brightness-Augmented CNN · interactive demo",
            bg=COLORS["header"], fg=COLORS["header_muted"], font=(FONT, 9), anchor="w",
        ).pack(anchor="w", padx=20)

    def _build_body(self) -> None:
        body = tk.Frame(self.root, bg=COLORS["bg"])
        body.pack(fill="both", expand=True, padx=14, pady=12)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=COLORS["bg"], width=372)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        left.grid_propagate(False)
        left.pack_propagate(False)
        left.columnconfigure(0, weight=1)
        self._build_image_card(left).pack(fill="x")
        self._build_brightness_card(left).pack(fill="x", pady=(12, 0))

        notebook = ttk.Notebook(body)
        notebook.grid(row=0, column=1, sticky="nsew")
        self.notebook = notebook

        predict_tab = tk.Frame(notebook, bg=COLORS["bg"], padx=10, pady=10)
        predict_tab.columnconfigure(0, weight=1)
        predict_tab.columnconfigure(1, weight=1)
        predict_tab.rowconfigure(0, weight=1)
        self.cards = [
            ModelCard(predict_tab, "Baseline CNN", "models/base_cnn.keras"),
            ModelCard(predict_tab, "Brightness-Augmented CNN", "models/enhanced_cnn.keras"),
        ]
        for column, card in enumerate(self.cards):
            card.grid(row=0, column=column, sticky="nsew",
                      padx=(0, 6) if column == 0 else (6, 0))

        self.comparison_frame = tk.Frame(
            predict_tab, bg="#f8fafc", highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        self.comparison_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.comparison_var = tk.StringVar(value="Waiting for a prediction")
        self.comparison_label = tk.Label(
            self.comparison_frame, textvariable=self.comparison_var, bg="#f8fafc",
            fg=COLORS["ink"], font=(FONT_BOLD, 10), anchor="w", pady=8, padx=12,
        )
        self.comparison_label.pack(fill="x")

        tk.Label(
            predict_tab,
            text="← / →  change brightness    ·    Ctrl+O  open image    ·    R  random sample",
            bg=COLORS["bg"], fg=COLORS["muted"], font=(FONT, 8), anchor="w",
        ).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        notebook.add(predict_tab, text="Prediction")

        self.evaluation = EvaluationPanel(notebook, self.class_names)
        notebook.add(self.evaluation, text="Evaluation results")

    def _build_image_card(self, parent) -> tk.Frame:
        card = tk.Frame(parent, bg=COLORS["card"], highlightbackground=COLORS["border"],
                        highlightthickness=1)
        card.columnconfigure(0, weight=1)

        tk.Label(
            card, text="Image", bg=COLORS["card"], fg=COLORS["ink"],
            font=(FONT_BOLD, 11), anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))

        self.preview_label = tk.Label(
            card, bg="#0f172a", width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1],
        )
        self.preview_label.grid(row=1, column=0, padx=14)

        self.file_var = tk.StringVar(value="No image selected")
        self.truth_var = tk.StringVar(value="")
        tk.Label(
            card, textvariable=self.file_var, bg=COLORS["card"], fg=COLORS["ink"],
            font=(FONT, 9), anchor="w", wraplength=330, justify="left",
        ).grid(row=2, column=0, sticky="ew", padx=14, pady=(8, 0))
        tk.Label(
            card, textvariable=self.truth_var, bg=COLORS["card"], fg=COLORS["muted"],
            font=(FONT, 9), anchor="w",
        ).grid(row=3, column=0, sticky="ew", padx=14, pady=(2, 0))

        buttons = tk.Frame(card, bg=COLORS["card"])
        buttons.grid(row=4, column=0, sticky="ew", padx=14, pady=(10, 14))
        ttk.Button(buttons, text="Choose image…", command=self._choose_image).pack(side="left")
        ttk.Button(buttons, text="Random sample", command=self._random_sample).pack(
            side="left", padx=(8, 0)
        )
        return card

    def _build_brightness_card(self, parent) -> tk.Frame:
        card = tk.Frame(parent, bg=COLORS["card"], highlightbackground=COLORS["border"],
                        highlightthickness=1)
        card.columnconfigure(0, weight=1)

        head = tk.Frame(card, bg=COLORS["card"])
        head.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 0))
        head.columnconfigure(0, weight=1)
        tk.Label(
            head, text="Brightness", bg=COLORS["card"], fg=COLORS["ink"],
            font=(FONT_BOLD, 11), anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.brightness_var = tk.StringVar(value=f"{self.brightness}%")
        tk.Label(
            head, textvariable=self.brightness_var, bg=COLORS["card"],
            fg=COLORS["accent"], font=(FONT_BOLD, 12), anchor="e",
        ).grid(row=0, column=1, sticky="e")

        self.scale = ttk.Scale(
            card, from_=BRIGHTNESS_MIN, to=BRIGHTNESS_MAX, orient="horizontal",
            command=self._on_scale,
        )
        self.scale.set(self.brightness)
        self.scale.grid(row=1, column=0, sticky="ew", padx=14, pady=(8, 2))

        ticks = tk.Frame(card, bg=COLORS["card"], height=18)
        ticks.grid(row=2, column=0, sticky="ew", padx=14)
        ticks.grid_propagate(False)
        # The scale runs from 50 to 100, so 70 belongs at 40% of its width.
        for level, anchor in ((BRIGHTNESS_MIN, "nw"), (70, "n"), (BRIGHTNESS_MAX, "ne")):
            position = (level - BRIGHTNESS_MIN) / (BRIGHTNESS_MAX - BRIGHTNESS_MIN)
            tk.Label(
                ticks, text=f"{level}%", bg=COLORS["card"], fg=COLORS["muted"],
                font=(FONT, 8),
            ).place(relx=position, rely=0, anchor=anchor)
        self.level_hint = tk.Label(
            card, text="", bg=COLORS["card"], fg=COLORS["muted"], font=(FONT, 8),
            anchor="w", wraplength=330, justify="left",
        )
        self.level_hint.grid(row=3, column=0, sticky="ew", padx=14, pady=(4, 0))

        actions = tk.Frame(card, bg=COLORS["card"])
        actions.grid(row=4, column=0, sticky="ew", padx=14, pady=(8, 14))
        ttk.Button(actions, text="Reset to 100%", command=self._reset_brightness).pack(side="left")

        self.root.bind("<Left>", lambda _e: self._nudge(-BRIGHTNESS_STEP))
        self.root.bind("<Right>", lambda _e: self._nudge(BRIGHTNESS_STEP))
        self.root.bind("<Control-o>", lambda _e: self._choose_image())
        self.root.bind("<Key-r>", lambda _e: self._random_sample())
        return card

    def _build_status(self) -> None:
        bar = tk.Frame(self.root, bg="#e2e8f0", height=26)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        self.status_var = tk.StringVar(value="Starting…")
        tk.Label(
            bar, textvariable=self.status_var, bg="#e2e8f0", fg=COLORS["muted"],
            font=(FONT, 8), anchor="w",
        ).pack(side="left", padx=14)

    # -- models ------------------------------------------------------------
    def _read_accuracy(self) -> dict[tuple[int, str], float]:
        """Read the measured test accuracy, keyed by (brightness, model)."""
        path = RESULTS_DIR / "accuracy_summary.csv"
        scores: dict[tuple[int, str], float] = {}
        if not path.is_file():
            return scores
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("split") != "test":
                    continue
                model = "baseline" if row["model"].startswith("Baseline") else "augmented"
                scores[(int(row["brightness_pct"]), model)] = float(row["accuracy_pct"])
        return scores

    def _accuracy_text(self, model: str) -> str:
        """Describe the measured accuracy at the current brightness, if any."""
        score = self.accuracy.get((self.brightness, model))
        if score is None:
            return "Accuracy was measured at 100%, 70% and 50% only."
        return f"Test-set accuracy at {self.brightness}%: {score:.2f}%"

    def _load_models_async(self) -> None:
        for card in self.cards:
            card.show_message("Loading models…")
        self.status_var.set("Loading the two checkpoints (the first run takes a few seconds)…")
        threading.Thread(target=self._load_models, daemon=True).start()
        self.root.after(120, self._poll_models)

    def _load_models(self) -> None:
        """Worker thread: load both checkpoints, then publish the result."""
        try:
            paths = [PROJECT_DIR / "models" / "base_cnn.keras",
                     PROJECT_DIR / "models" / "enhanced_cnn.keras"]
            missing = [path.name for path in paths if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    "Missing model file(s): " + ", ".join(missing)
                    + "\nPut them in the models folder next to main.py."
                )
            self._model_result = ("ok", [load_model(path) for path in paths])
        except Exception as error:  # noqa: BLE001 - shown to the user
            self._model_result = ("error", error)

    def _poll_models(self) -> None:
        """Main thread: wait for the worker without touching Tk from it."""
        if self._model_result is None:
            self.root.after(120, self._poll_models)
            return
        status, payload = self._model_result
        self._model_result = None
        if status == "ok":
            self._on_models_loaded(payload)
        else:
            self._on_models_failed(payload)

    def _on_models_loaded(self, models: list) -> None:
        self.models = models
        self.status_var.set(
            f"Models ready · {len(self.class_names)} classes · "
            f"input {IMAGE_SIZE[0]}×{IMAGE_SIZE[1]} px"
        )
        self._predict()
        if self.image_path is None:
            for card in self.cards:
                card.show_message("Choose an image to start")

    def _on_models_failed(self, error: Exception) -> None:
        self.status_var.set("Could not load the models")
        for card in self.cards:
            card.show_message("Model not available")
        messagebox.showerror("Model loading failed", str(error))

    # -- image and prediction ---------------------------------------------
    def _select_start_image(self, image: Path | None) -> None:
        if image is not None and Path(image).is_file():
            self._load_image(Path(image))
        else:
            self._random_sample()

    def _choose_image(self) -> None:
        initial = SAMPLES_DIR if SAMPLES_DIR.is_dir() else PROJECT_DIR
        filename = filedialog.askopenfilename(
            title="Choose a traffic sign image",
            initialdir=str(initial),
            filetypes=[("Images", "*.png *.jpg *.jpeg *.ppm *.bmp"), ("All files", "*.*")],
        )
        if filename:
            self._load_image(Path(filename))

    def _random_sample(self) -> None:
        if not SAMPLES_DIR.is_dir():
            return
        samples = sorted(SAMPLES_DIR.glob("*_original.png"))
        if not samples:
            return
        current = self.image_path
        choices = [path for path in samples if path != current] or samples
        self._load_image(choices[np.random.randint(len(choices))])

    def _load_image(self, path: Path) -> None:
        try:
            with Image.open(path) as opened:
                # Phone photos store the rotation in EXIF; apply it once here so
                # the preview and the model input look the same way up.
                # https://pillow.readthedocs.io/en/stable/reference/ImageOps.html
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except OSError as error:
            messagebox.showerror("Cannot open image", f"{path.name}\n{error}")
            return
        self.image_path = path
        self.preview_image = image
        self.file_var.set(path.name)
        truth = ground_truth_from_filename(path)
        if truth is None:
            self.truth_var.set("Ground truth: unknown for this file name")
        else:
            self.truth_var.set(f"Ground truth: {truth:02d} · {self.class_names[truth]}")
        self._update_preview()
        self._predict()

    def _on_scale(self, value: str) -> None:
        percent = int(round(float(value) / BRIGHTNESS_STEP) * BRIGHTNESS_STEP)
        percent = max(BRIGHTNESS_MIN, min(BRIGHTNESS_MAX, percent))
        if percent == self.brightness:
            return
        self.brightness = percent
        self.brightness_var.set(f"{percent}%")
        self._update_level_hint()
        if self._refresh_job is not None:
            self.root.after_cancel(self._refresh_job)
        self._refresh_job = self.root.after(40, self._refresh)

    def _nudge(self, delta: int) -> None:
        target = max(BRIGHTNESS_MIN, min(BRIGHTNESS_MAX, self.brightness + delta))
        self.scale.set(target)

    def _reset_brightness(self) -> None:
        self.scale.set(DEFAULT_BRIGHTNESS)

    def _update_level_hint(self) -> None:
        if self.brightness in MEASURED_LEVELS:
            self.level_hint.configure(
                text=f"{self.brightness}% is one of the levels measured in the evaluation tab."
            )
        else:
            self.level_hint.configure(
                text=f"{self.brightness}% is between the measured levels (100%, 70%, 50%)."
            )

    def _refresh(self) -> None:
        self._refresh_job = None
        self._update_preview()
        self._predict()

    def _update_preview(self) -> None:
        if self.preview_image is None:
            return
        image = self.preview_image.copy()
        scale = min(PREVIEW_SIZE[0] / image.width, PREVIEW_SIZE[1] / image.height)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
        image = ImageEnhance.Brightness(image).enhance(self.brightness / 100)
        self._preview_photo = ImageTk.PhotoImage(image)
        self.preview_label.configure(image=self._preview_photo)
        self._update_level_hint()

    def _predict(self) -> None:
        if self.models is None or self.preview_image is None:
            return
        pixels = adjust_brightness(preprocess(self.preview_image), self.brightness)
        batch = np.expand_dims(pixels, axis=0)
        truth = ground_truth_from_filename(self.image_path) if self.image_path else None
        results = []
        for card, model, key in zip(self.cards, self.models, ("baseline", "augmented")):
            probabilities = np.asarray(model(batch, training=False))[0]
            top = top_predictions(probabilities, self.class_names)
            card.show_result(top[0][0], top[0][1], top[0][2], top, truth)
            card.set_footer(self._accuracy_text(key))
            results.append(top)
        self._show_comparison(*results)

    def _show_comparison(self, baseline: list, augmented: list) -> None:
        """Summarise whether the two checkpoints agree at this brightness."""
        base_id, base_name, base_prob = baseline[0]
        aug_id, aug_name, aug_prob = augmented[0]
        if base_id == aug_id:
            self.comparison_var.set(
                f"✓  Both models agree: {base_name} (class {base_id:02d}) "
                f"at {self.brightness}% brightness"
            )
            self.comparison_label.configure(fg=COLORS["ok"])
        else:
            self.comparison_var.set(
                f"⚠  Models disagree — Baseline: {base_name} ({base_prob * 100:.1f}%)   ·   "
                f"Augmented: {aug_name} ({aug_prob * 100:.1f}%)"
            )
            self.comparison_label.configure(fg="#b45309")


# --------------------------------------------------------------------------- #
# Headless self-test
# --------------------------------------------------------------------------- #
def run_self_test() -> int:
    """Check the import chain, both models and the brightness formula."""
    class_names = load_class_names()
    sample = SAMPLES_DIR / "14_original.png"
    if not sample.is_file():
        samples = sorted(SAMPLES_DIR.glob("*_original.png"))
        if not samples:
            print("No sample images found in samples/.")
            return 1
        sample = samples[0]

    pixels = preprocess(sample)
    print(f"preprocess: {sample.name} -> {pixels.shape} {pixels.dtype} "
          f"range [{pixels.min():.2f}, {pixels.max():.2f}]")

    from evaluate import apply_brightness  # the evaluation module's own formula

    for level in MEASURED_LEVELS:
        if not np.allclose(adjust_brightness(pixels, level), apply_brightness(pixels, level)):
            print(f"Brightness mismatch at {level}%")
            return 1
    print("brightness: identical to evaluate.apply_brightness at 100%, 70%, 50%")

    truth = ground_truth_from_filename(sample)
    for label, filename in (("baseline", "base_cnn.keras"),
                            ("augmented", "enhanced_cnn.keras")):
        path = MODEL_DIR / filename
        model = load_model(path)
        print(f"{label}: {filename} {model.input_shape} -> {model.output_shape}")
        for level in MEASURED_LEVELS:
            output = np.asarray(model(np.expand_dims(adjust_brightness(pixels, level), 0),
                                      training=False))[0]
            top = top_predictions(output, class_names)
            print(f"  {level:3d}%  {top[0][1]:<28} {top[0][2] * 100:5.1f}%  "
                  f"(top-3: {', '.join(f'{name} {prob * 100:.1f}%' for _, name, prob in top)})")
        if truth is not None and top[0][0] == truth:
            print(f"  ground truth {truth} recognised")
    print("self-test passed")
    return 0


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """Parse the command line and either open the window or run the self-test."""
    parser = argparse.ArgumentParser(description="Interactive traffic sign demo.")
    parser.add_argument("--image", type=Path, help="image shown at start-up")
    parser.add_argument("--brightness", type=int, default=DEFAULT_BRIGHTNESS,
                        help="starting brightness in percent (50-100)")
    parser.add_argument("--self-test", action="store_true",
                        help="check the models and the pipeline without opening a window")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    brightness = max(BRIGHTNESS_MIN, min(BRIGHTNESS_MAX, args.brightness))
    class_names = load_class_names()

    root = tk.Tk()
    DemoApp(root, class_names, args.image, brightness)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
