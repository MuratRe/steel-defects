import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

from steel_defects.data.classes import NAMES
from steel_defects.data.split import (
    BACKGROUND,
    assign_strata,
    read_image_classes,
    stratified_split,
    write_dataset_yaml,
    write_split_lists,
)

SPLITS = {"train": ["a.jpg", "b.jpg"], "val": ["c.jpg"], "test": ["d.jpg"]}


def test_single_class() -> None:
    assert assign_strata({"a": {3}}) == {"a": 3}


def test_rare_class() -> None:
    assert assign_strata({"a": {1, 2, 3}, "b": {0}, "c": {2, 3, 4}}) == {"a": 1, "b": 0, "c": 4}


def test_empty_background() -> None:
    assert assign_strata({"a": {1}, "b": set()})["b"] == BACKGROUND


def test_equal_freq_class() -> None:
    assert assign_strata({"a": {1, 8}, "b": {1}, "c": {8}}) == {"a": 1, "b": 1, "c": 8}


def test_keys_equal() -> None:
    assert (
        assign_strata({"a": {1, 2}, "b": {1, 11}, "c": {5, 7}}).keys()
        == {"a": 2, "b": 11, "c": 5}.keys()
    )


def test_empty_input() -> None:
    assert assign_strata({}) == {}


def test_split_proportions() -> None:
    split = stratified_split({f"img{i}": i % 3 for i in range(100)})
    all_names = split["train"] + split["val"] + split["test"]
    assert len(split["train"]) / len(all_names) == pytest.approx(0.7, abs=0.02)
    assert len(split["val"]) / len(all_names) == pytest.approx(0.15, abs=0.02)
    assert len(split["test"]) / len(all_names) == pytest.approx(0.15, abs=0.02)


def test_split_integrity() -> None:
    d = {f"img{i}": i % 3 for i in range(100)}
    strat_d = stratified_split(d)
    all_names = strat_d["train"] + strat_d["val"] + strat_d["test"]
    assert sorted(all_names) == sorted(d)


def test_split_equal_seed() -> None:
    d = {f"img{i}": i % 3 for i in range(100)}
    strat_d1 = stratified_split(d, seed=42)
    strat_d2 = stratified_split(d, seed=42)
    assert strat_d1 == strat_d2


def test_split_diff_seed() -> None:
    d = {f"img{i}": i % 3 for i in range(100)}
    strat_d1 = stratified_split(d, seed=42)
    strat_d2 = stratified_split(d, seed=0)
    assert strat_d1 != strat_d2


def test_strata_preserved() -> None:
    strata = {f"img{i:03d}": 0 if i < 60 else 1 if i < 90 else 2 for i in range(100)}
    split = stratified_split(strata)
    totals = Counter(strata.values())
    for part, frac in [("train", 0.7), ("val", 0.15), ("test", 0.15)]:
        counts = Counter(strata[n] for n in split[part])
        for c, total in totals.items():
            assert counts[c] > 0
            assert counts[c] == pytest.approx(total * frac, abs=1.5)


def test_order_independent() -> None:
    d = {f"img{i:03d}": i % 3 for i in range(100)}
    reversed_d = dict(reversed(list(d.items())))
    assert stratified_split(d) == stratified_split(reversed_d)


def test_bad_sizes_raise() -> None:
    d = {f"img{i:03d}": i % 3 for i in range(100)}
    with pytest.raises(ValueError, match="split sizes"):
        stratified_split(d, val_size=0.6, test_size=0.6)


def test_strat_small_to_train() -> None:
    d = {f"img{i:03d}": i % 3 for i in range(100)}
    small = {f"s{i}": 5 for i in range(6)}
    split = stratified_split(d | small)
    assert set(small) <= set(split["train"])


def test_strat_min_to_split() -> None:
    d = {f"img{i:03d}": i % 3 for i in range(100)}
    small = {f"s{i}": 5 for i in range(7)}
    split = stratified_split(d | small)
    for part in ("train", "val", "test"):
        assert any(n in small for n in split[part])


def make_dataset(root: Path, files: dict[str, str | None]) -> None:
    """Create root/images/<name> (empty) and root/labels/<stem>.txt.

    files: image name → label file content, or None to skip the .txt.
    """
    (root / "images").mkdir()
    (root / "labels").mkdir()
    for name, content in files.items():
        (root / "images" / name).write_bytes(b"")
        if content is not None:
            (root / "labels" / f"{Path(name).stem}.txt").write_text(content, encoding="utf-8")


def test_reads_classes(tmp_path: Path) -> None:
    make_dataset(
        tmp_path,
        {
            "a.jpg": "0 0.5 0.5 0.1 0.1\n3 0.2 0.2 0.1 0.1\n0 0.7 0.7 0.1 0.1\n",
            "b.jpg": "",
        },
    )
    assert read_image_classes(tmp_path) == {"a.jpg": {0, 3}, "b.jpg": set()}


def test_missing_label_raises(tmp_path: Path) -> None:
    make_dataset(tmp_path, {"a.jpg": None})
    with pytest.raises(FileNotFoundError, match=re.escape("a.txt")):
        read_image_classes(tmp_path)


def test_lines_format(tmp_path: Path) -> None:
    write_split_lists(SPLITS, tmp_path)
    lines = (tmp_path / "train.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(line.startswith("./images/") for line in lines)


def test_paths_resolve_from_txt_location(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    for names in SPLITS.values():
        for name in names:
            (tmp_path / "images" / name).write_bytes(b"")

    write_split_lists(SPLITS, tmp_path)

    for split in SPLITS:
        txt_path = tmp_path / f"{split}.txt"
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            assert (txt_path.parent / line).exists(), f"{line} from {txt_path.name} not found"


def test_existing_file_raises(tmp_path: Path) -> None:
    (tmp_path / "val.txt").write_text("old\n")
    with pytest.raises(FileExistsError, match=re.escape("val.txt")):
        write_split_lists(SPLITS, tmp_path)
    assert not (tmp_path / "train.txt").exists()


def test_dataset_yaml(tmp_path: Path) -> None:
    out = write_dataset_yaml(tmp_path, NAMES)
    cfg = yaml.safe_load(out.read_text(encoding="utf-8"))

    assert Path(cfg["path"]).is_absolute()
    assert Path(cfg["path"]) == tmp_path.resolve()
    assert cfg["train"] == "train.txt"
    assert cfg["names"][0] == "punching_hole"
    assert cfg["names"] == NAMES
