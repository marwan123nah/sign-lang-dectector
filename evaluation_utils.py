"""Shared reporting for held-out landmark-model evaluations."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


def report_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str,
) -> float:
    if len(y_true) == 0:
        raise ValueError("No examples are available for evaluation.")
    indices = np.arange(len(labels))
    matrix = confusion_matrix(y_true, y_pred, labels=indices)
    accuracy = float(accuracy_score(y_true, y_pred))
    print(f"{title} accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("Confusion matrix (rows=actual, columns=predicted):")
    print("       " + " ".join(f"{name:>5}" for name in labels))
    for label, row in zip(labels, matrix):
        print(f"{label:>5}  " + " ".join(f"{int(value):5d}" for value in row))

    pairs = []
    for first in range(len(labels)):
        for second in range(first + 1, len(labels)):
            forward = int(matrix[first, second])
            reverse = int(matrix[second, first])
            if forward + reverse:
                pairs.append((forward + reverse, first, second, forward, reverse))
    pairs.sort(reverse=True)
    print("Most confused label pairs:")
    if not pairs:
        print("  No errors in this evaluation set.")
    for total, first, second, forward, reverse in pairs[:10]:
        print(
            f"  {labels[first]} <-> {labels[second]}: {total} "
            f"({labels[first]}->{labels[second]} {forward}, "
            f"{labels[second]}->{labels[first]} {reverse})"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(max(10, len(labels) * 0.55), max(8, len(labels) * 0.45)))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=axis,
        cmap="Blues",
        xticks_rotation=90,
        values_format="d",
        colorbar=True,
    )
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    print(f"Confusion matrix saved to {output_path}")
    return accuracy
