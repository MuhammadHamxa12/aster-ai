from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve


def save_evaluation_plots(labels, scores, metrics: dict, output: Path) -> None:
    figure = Figure(figsize=(11, 4.5), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    curve, confusion = figure.subplots(1, 2)
    precision, recall, _ = precision_recall_curve(labels, scores)
    curve.step(recall, precision, where="post", color="#17685b", label="Logistic regression")
    curve.axhline(labels.mean(), linestyle="--", color="#6c7280", label="Test prevalence")
    curve.scatter(
        metrics["recall"], metrics["precision"], color="#ab4e23", zorder=3, label="Saved cutoff"
    )
    curve.set(title="Precision–recall", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    curve.xaxis.set_major_formatter(PercentFormatter(1))
    curve.yaxis.set_major_formatter(PercentFormatter(1))
    curve.legend(loc="upper right")
    ConfusionMatrixDisplay(
        np.asarray(metrics["confusion_matrix"]), display_labels=["On time", "Late"]
    ).plot(ax=confusion, cmap="Blues", colorbar=False, values_format=",d")
    confusion.set_title("Confusion matrix at saved cutoff")
    figure.suptitle("Late delivery · held-out orders")
    figure.savefig(output, dpi=160)
