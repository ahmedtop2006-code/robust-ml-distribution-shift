"""Shared figure style for the project (static, publication figures).

Colour is assigned by model identity in a fixed order (never by rank), from a validated categorical palette.
Five lines on one panel pass the adjacent-pair colour checks but not every pair, so every line chart also
uses a distinct marker per model and direct labels; scatter-type figures use position or facets instead of colour.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

MODEL_ORDER = ["logistic_regression", "decision_tree", "random_forest", "knn", "svm"]
MODEL_LABEL = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree",
               "random_forest": "Random forest", "knn": "KNN", "svm": "SVM"}
MODEL_COLOR = {"logistic_regression": "#257de0", "decision_tree": "#f47230", "random_forest": "#00b894",
               "knn": "#f2a600", "svm": "#ee7fac"}
MODEL_MARKER = {"logistic_regression": "o", "decision_tree": "s", "random_forest": "^", "knn": "D", "svm": "v"}
SUBPOP_LABEL = {"older_workers": "Older workers (age ≥ 55)", "part_time": "Part-time (< 35 h/week)",
                "low_education": "High-school diploma or less"}

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SINGLE = "#257de0"          # one-series colour (slot 1)


def set_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "lines.linewidth": 1.8, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9, "text.color": INK,
    })


def label_line_end(ax, x, y, text, color=INK, dx=0.02):
    """Direct label at the end of a line (text in ink, not the series colour)."""
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=color)


def add_caption(fig, text, y=-0.02):
    fig.text(0.01, y, text, ha="left", va="top", fontsize=8.5, color=INK_2, wrap=True)


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print("Saved:", path)
