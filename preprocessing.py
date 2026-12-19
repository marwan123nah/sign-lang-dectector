"""Prepare cached landmark features for ASL MLP training."""

from __future__ import annotations

from prepare_hand_dataset import prepare_landmark_dataset


def load_landmark_dataset():
    """Extract/cache Kaggle landmarks and merge labeled webcam rows."""
    return prepare_landmark_dataset()


if __name__ == "__main__":
    dataset = load_landmark_dataset()
    labels = dataset["label_names"]
    counts = [int((dataset["labels"] == index).sum()) for index in range(len(labels))]
    for name, count in zip(labels, counts):
        print(f"{name}: {count} examples")
