from collections import Counter
from collections.abc import Mapping

from steel_defects.data.classes import NAMES
from steel_defects.data.split import (
    BACKGROUND,
    assign_strata,
    read_image_classes,
    stratified_split,
    write_dataset_yaml,
    write_split_lists,
)
from steel_defects.paths import YOLO

SEED = 0
PARTS = ("train", "val", "test")


def print_report(
    image_classes: Mapping[str, set[int]],
    strata: Mapping[str, int],
    splits: Mapping[str, list[str]],
    seed: int,
) -> None:

    total = sum(len(splits[p]) for p in PARTS)
    print(f"seed={seed}")
    print("  ".join(f"{p}={len(splits[p])}" for p in PARTS) + f"  total={total}")

    per_class: dict[int, Counter[str]] = {c: Counter() for c in NAMES}
    for part in PARTS:
        for name in splits[part]:
            for c in image_classes[name]:
                per_class[c][part] += 1

    print(f"\n{'class':<15}{'train':>7}{'val':>7}{'test':>7}{'val%':>8}{'test%':>8}")
    for c, cls_name in sorted(NAMES.items()):
        tr, va, te = (per_class[c][p] for p in PARTS)
        n = tr + va + te or 1
        print(f"{cls_name:<15}{tr:>7}{va:>7}{te:>7}{va / n:>8.1%}{te / n:>8.1%}")

    sizes = Counter(strata.values())
    held_out = Counter(strata[n] for p in ("val", "test") for n in splits[p])
    print("\nstrata entirely in train:")
    for s in sorted(sizes):
        if held_out[s] == 0:
            label = "background" if s == BACKGROUND else NAMES[s]
            print(f"  {label:<15}{sizes[s]:>5}")


def main() -> None:
    image_classes = read_image_classes(YOLO)
    strata = assign_strata(image_classes)
    splits = stratified_split(strata, seed=SEED)

    all_names = [n for p in PARTS for n in splits[p]]
    assert len(all_names) == len(set(all_names)) == len(image_classes), (
        "сплит потерял или задублировал картинки"
    )

    print_report(image_classes, strata, splits, SEED)

    write_split_lists(splits, YOLO)
    print(f"\n{write_dataset_yaml(YOLO, NAMES)}")


if __name__ == "__main__":
    main()
