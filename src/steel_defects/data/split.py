import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split

BACKGROUND = -1


def assign_strata(image_classes: Mapping[str, set[int]]) -> dict[str, int]:
    freq = Counter(c for classes in image_classes.values() for c in classes)
    return {
        img: min(classes, key=lambda c: (freq[c], c)) if classes else BACKGROUND
        for img, classes in image_classes.items()
    }


def read_image_classes(root: Path) -> dict[str, set[int]]:
    images_dir, labels_dir = root / "images", root / "labels"
    result: dict[str, set[int]] = {}
    for im in sorted(images_dir.iterdir()):
        lines = (labels_dir / f"{im.stem}.txt").read_text(encoding="utf-8").splitlines()
        result[im.name] = {int(line.split()[0]) for line in lines if line.strip()}
    return result


def stratified_split(
    strata: Mapping[str, int], val_size: float = 0.15, test_size: float = 0.15, seed: int = 0
) -> dict[str, list[str]]:
    """Split images into train/val/test, preserving stratum proportions.

    Strata with fewer than ceil(2 / (val_size + test_size)) images cannot be
    split three ways and go entirely to train.

    Returns:
        {"train": [...], "val": [...], "test": [...]} with image names.
    """
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError(f"bad split sizes: val={val_size}, test={test_size}")

    min_size = math.ceil(2 / (val_size + test_size))
    items = sorted(strata.items())
    sizes = Counter(lab for _, lab in items)
    train_min_strat = [n for n, lab in items if sizes[lab] < min_size]
    names = [n for n, lab in items if sizes[lab] >= min_size]
    labels = [lab for _, lab in items if sizes[lab] >= min_size]

    train, rest, _, rest_labels = train_test_split(
        names, labels, test_size=val_size + test_size, stratify=labels, random_state=seed
    )
    val, test, _, _ = train_test_split(
        rest,
        rest_labels,
        test_size=test_size / (test_size + val_size),
        stratify=rest_labels,
        random_state=seed,
    )
    return {"train": sorted(train + train_min_strat), "val": val, "test": test}


def write_split_lists(splits: Mapping[str, list[str]], root: Path) -> None:
    """Write root/<split>.txt with one './images/<name>' path per line.

    Raises:
        FileExistsError: If any of the split files already exists (nothing is written).
    """
    paths = {split: root / f"{split}.txt" for split in splits}
    existing = [p for p in paths.values() if p.exists()]
    if existing:
        raise FileExistsError(f"split files already exist: {[str(p) for p in existing]}")

    root.mkdir(parents=True, exist_ok=True)
    for split, names in splits.items():
        lines = [f"./images/{name}" for name in sorted(names)]
        text = "\n".join(lines) + "\n" if lines else ""
        paths[split].write_text(text, encoding="utf-8")


def write_dataset_yaml(root: Path, names: Mapping[int, str], filename: str = "gc10.yaml") -> Path:
    """Write the Ultralytics dataset config to root/filename.

    `path` is absolute: Ultralytics resolves a relative `path` against its own
    `datasets_dir` setting, not against the yaml location.

    Raises:
        ValueError: If class ids are not 0..n-1.
    """
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"class ids must be contiguous 0..{len(names) - 1}, got {sorted(names)}")

    config = {
        "path": str(root.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": dict(sorted(names.items())),
    }
    out = root / filename
    out.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return out
