"""Utilities for the Driver Monitoring course project."""

from collections import Counter
from math import isfinite
from pathlib import Path
import hashlib
import shutil


CLASSES = ("Open Eye", "Closed Eye", "Cigarette", "Phone", "Seatbelt")
SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def class_f1(precision, recall):
    """Compute F1 for each paired class; a class with P=R=0 scores zero."""
    precision, recall = list(precision), list(recall)
    if len(precision) != len(recall):
        raise ValueError("Precision and recall must have the same length.")
    return [2 * p * r / (p + r) if p + r else 0.0
            for p, r in zip(precision, recall)]


def macro_f1(precision, recall):
    scores = class_f1(precision, recall)
    if not scores:
        raise ValueError("At least one class is required.")
    return sum(scores) / len(scores)


def image_files(folder):
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def read_label(line):
    parts = line.split()
    if len(parts) != 5:
        raise ValueError("Expected five YOLO annotation fields.")
    cls = int(parts[0])
    x, y, w, h = map(float, parts[1:])
    if not (0 <= cls < len(CLASSES) and all(isfinite(v) for v in (x, y, w, h))
            and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ValueError("Invalid class or normalized coordinates.")
    return cls, x, y, w, h


def boundary_excess(x, y, w, h):
    return max(0.0, -(x-w/2), -(y-h/2), x+w/2-1, y+h/2-1)


def audit_dataset(root, check_images=False, tolerance=1e-6, exact_duplicates=False):
    """Inspect the supplied dataset without modifying it."""
    root = Path(root)
    summary, counts = [], Counter()
    seen_hashes = {}
    duplicate_pairs = []
    if check_images:
        import cv2
    for split in SPLITS:
        images_dir, labels_dir = root / split / "images", root / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(f"Missing dataset folders for {split}: {root}")
        imgs = image_files(images_dir)
        labels = {p.stem: p for p in labels_dir.glob("*.txt")}
        stats = Counter(images=len(imgs), label_files=len(labels))
        stems = {im.stem for im in imgs}
        stats["orphan_labels"] = len(set(labels) - stems)
        for im in imgs:
            if check_images and cv2.imread(str(im)) is None:
                stats["unreadable_images"] += 1
            if exact_duplicates:
                digest = hashlib.sha256(im.read_bytes()).hexdigest()
                previous = seen_hashes.setdefault(digest, (split, im.name))
                if previous[0] != split:
                    duplicate_pairs.append((previous[0], previous[1], split, im.name))
            label = labels.get(im.stem)
            if label is None:
                stats["missing_labels"] += 1
                continue
            lines = label.read_text(encoding="utf-8").splitlines()
            if not any(line.strip() for line in lines):
                stats["empty_label_files"] += 1
            for line in lines:
                if not line.strip():
                    stats["empty_lines"] += 1
                    continue
                try:
                    cls, x, y, w, h = read_label(line)
                except ValueError:
                    stats["invalid_annotations"] += 1
                    continue
                stats["annotations"] += 1
                counts[(split, CLASSES[cls])] += 1
                excess = boundary_excess(x, y, w, h)
                if excess > 0:
                    stats["strict_boundary_overshoot"] += 1
                if excess > tolerance:
                    stats["boundary_beyond_tolerance"] += 1
        fields = ("images", "label_files", "annotations", "missing_labels",
                  "orphan_labels", "empty_label_files", "empty_lines",
                  "invalid_annotations", "unreadable_images",
                  "strict_boundary_overshoot", "boundary_beyond_tolerance")
        summary.append({"split": split, **{field: stats[field] for field in fields}})
    return summary, counts, duplicate_pairs


def corrected_copy(source, destination):
    """Demonstrate bounding-box clipping on a new copy, never the original."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination.exists():
        raise ValueError("Choose a new destination outside the original dataset.")
    shutil.copytree(source, destination)
    corrected = 0
    for split in SPLITS:
        for file in (destination / split / "labels").glob("*.txt"):
            lines = []
            for line in file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cls, x, y, w, h = read_label(line)
                x1, y1, x2, y2 = x-w/2, y-h/2, x+w/2, y+h/2
                clipped = tuple(min(1.0, max(0.0, v)) for v in (x1,y1,x2,y2))
                if clipped != (x1,y1,x2,y2):
                    corrected += 1
                x1,y1,x2,y2 = clipped
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Degenerate box after clipping: {file}")
                lines.append(f"{cls} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}")
            file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return corrected

