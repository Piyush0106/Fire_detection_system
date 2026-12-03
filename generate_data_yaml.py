"""
Generate a YOLO data.yaml for a dataset that has images/labels but no
YAML config yet.

It scans your label .txt files to find every class ID actually used
(YOLO label lines look like: "<class_id> <x_center> <y_center> <w> <h>"),
then asks you to name each class ID it found, and writes data.yaml.

Usage
-----
    python generate_data_yaml.py --root home_fire_dataset

Expects (adjust with flags if yours differs):
    home_fire_dataset/
      train/images/*.jpg   train/labels/*.txt
      val/images/*.jpg     val/labels/*.txt
      test/images/*.jpg    test/labels/*.txt   (optional)

Output: data.yaml written into --root (or wherever --out points).
"""

import argparse
import os
from pathlib import Path


def find_label_dir(root: Path, split: str, labels_subdir: str):
    candidates = [
        root / split / labels_subdir,
        root / labels_subdir / split,
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def find_images_dir(root: Path, split: str, images_subdir: str):
    candidates = [
        root / split / images_subdir,
        root / images_subdir / split,
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def scan_class_ids(labels_dir: Path):
    class_ids = set()
    if not labels_dir:
        return class_ids
    for txt_file in labels_dir.glob("*.txt"):
        try:
            with open(txt_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    class_id = int(line.split()[0])
                    class_ids.add(class_id)
        except (ValueError, IndexError):
            continue  # skip malformed lines rather than crash the whole scan
    return class_ids


def main():
    p = argparse.ArgumentParser(description="Generate data.yaml from an existing YOLO-style dataset")
    p.add_argument("--root", required=True, help="Path to the dataset root folder")
    p.add_argument("--images-subdir", default="images", help="Name of the images subfolder (default: images)")
    p.add_argument("--labels-subdir", default="labels", help="Name of the labels subfolder (default: labels)")
    p.add_argument("--out", default=None, help="Output path for data.yaml (default: <root>/data.yaml)")
    args = p.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"Root folder not found: {root}")

    splits = {}
    all_class_ids = set()

    for split in ("train", "val", "test"):
        images_dir = find_images_dir(root, split, args.images_subdir)
        labels_dir = find_label_dir(root, split, args.labels_subdir)

        if images_dir is None:
            if split in ("train", "val"):
                print(f"WARNING: could not find an images folder for '{split}' under {root}")
            continue

        splits[split] = images_dir
        n_images = len(list(images_dir.glob("*.*")))
        class_ids = scan_class_ids(labels_dir)
        all_class_ids |= class_ids

        n_labels = len(list(labels_dir.glob("*.txt"))) if labels_dir else 0
        print(f"[{split}] images: {n_images}  label files: {n_labels}  "
              f"classes seen: {sorted(class_ids) if class_ids else 'none found'}")

    if "train" not in splits:
        raise SystemExit(
            "Could not locate a 'train' images folder. Re-check your folder "
            "structure, or pass --images-subdir / --labels-subdir if your "
            "dataset uses different folder names."
        )

    if not all_class_ids:
        raise SystemExit(
            "No class IDs found in any label files. Either the labels folder "
            "is empty/misnamed, or the dataset genuinely has no annotations yet."
        )

    max_id = max(all_class_ids)
    print(f"\nFound class IDs 0..{max_id} across the dataset.")
    print("Enter a name for each class ID (press Enter to accept the default shown):\n")

    default_names = {0: "fire", 1: "smoke"}
    names = {}
    for class_id in range(max_id + 1):
        default = default_names.get(class_id, f"class{class_id}")
        entered = input(f"  Class {class_id} name [{default}]: ").strip()
        names[class_id] = entered or default

    out_path = Path(args.out) if args.out else root / "data.yaml"

    lines = []
    for split, images_dir in splits.items():
        rel_path = os.path.relpath(images_dir, out_path.parent)
        lines.append(f"{split}: {rel_path}")
    lines.append("names:")
    for class_id, name in names.items():
        lines.append(f"  {class_id}: {name}")

    yaml_text = "\n".join(lines) + "\n"
    out_path.write_text(yaml_text)

    print(f"\nWrote {out_path}\n")
    print(yaml_text)
    print("You can now run:")
    print(f'  python train_yolo.py --data "{out_path}" --epochs 100')


if __name__ == "__main__":
    main()
