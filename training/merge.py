"""Merge several YOLO datasets into the 4 JolScan classes.

Used by the Colab notebook; can also be run locally:
    python merge.py <out_dir> <dataset_dir>:<rule_name> [...]
"""
import random
import shutil
import sys
from pathlib import Path

import yaml

TARGET = ["pothole", "crack", "manhole", "steam"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Rules: list of (keyword, target). First keyword found in the lower-cased
# class name wins. target None = drop the box (e.g. a normal closed manhole).
RULES = {
    "road": [("pothole", "pothole"), ("d40", "pothole"), ("hole", "pothole"),
             ("crack", "crack"), ("d00", "crack"), ("d10", "crack"), ("d20", "crack")],
    "manhole": [("open", "manhole"), ("improper", "manhole"), ("broken", "manhole"),
                ("missing", "manhole"), ("damag", "manhole"), ("closed", None), ("present", None),
                ("concrete", None), ("metal", None)],
    "steam": [("steam", "steam"), ("vapor", "steam"), ("vapour", "steam")],
    "own": [(t, t) for t in TARGET],  # your own labels use the target names
}


def read_names(ds: Path):
    names = yaml.safe_load((ds / "data.yaml").read_text(encoding="utf-8"))["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def build_map(names, rule):
    out = {}
    for i, n in names.items():
        low = str(n).lower()
        out[i] = next((t for kw, t in RULES[rule] if kw in low), None)
    return out


def find_splits(ds: Path):
    """Yield (split, images_dir) for Roboflow (train/valid/test) or plain layouts."""
    for split in ("train", "valid", "val", "test"):
        for cand in (ds / split / "images", ds / "images" / split):
            if cand.is_dir():
                yield ("val" if split in ("valid", "val", "test") else "train"), cand


def label_for(img: Path):
    p = img.parent.parent / "labels" / (img.stem + ".txt")
    if not p.exists():  # images/<split>/x.jpg -> labels/<split>/x.txt
        p = img.parent.parent.parent / "labels" / img.parent.name / (img.stem + ".txt")
    return p


def merge(out: Path, sources, max_images=3000, background_ratio=0.15, seed=0):
    """sources: list of (dataset_dir, rule_name, prefix). Returns stats dict."""
    rnd = random.Random(seed)
    for s in ("train", "val"):
        (out / s / "images").mkdir(parents=True, exist_ok=True)
        (out / s / "labels").mkdir(parents=True, exist_ok=True)
    stats = {t: 0 for t in TARGET}
    stats["images"] = 0
    for ds, rule, prefix in sources:
        ds = Path(ds)
        names = read_names(ds)
        cmap = build_map(names, rule)
        print(f"\n{prefix}: класс атаулары -> JolScan")
        for i, n in names.items():
            print(f"   {n!r:30} -> {cmap[i] or '(алынбайды)'}")
        items = [(sp, img) for sp, d in find_splits(ds) for img in d.iterdir() if img.suffix.lower() in IMG_EXT]
        rnd.shuffle(items)
        kept = bg = 0
        for sp, img in items:
            if kept >= max_images:
                break
            lines = []
            lp = label_for(img)
            if lp.exists():
                for ln in lp.read_text().splitlines():
                    parts = ln.split()
                    if len(parts) < 5:
                        continue
                    tgt = cmap.get(int(float(parts[0])))
                    if tgt:
                        coords = parts[1:]
                        if len(coords) > 4:  # polygon (segmentation) -> bounding box
                            xs, ys = [float(v) for v in coords[0::2]], [float(v) for v in coords[1::2]]
                            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                            coords = [f"{(x1 + x2) / 2:.6f}", f"{(y1 + y2) / 2:.6f}", f"{x2 - x1:.6f}", f"{y2 - y1:.6f}"]
                        lines.append(" ".join([str(TARGET.index(tgt))] + coords))
                        stats[tgt] += 1
            if not lines:  # keep a few images without defects as negatives
                if bg >= background_ratio * max(1, kept):
                    continue
                bg += 1
            name = f"{prefix}_{img.stem}"[:150]
            shutil.copy(img, out / sp / "images" / (name + img.suffix.lower()))
            (out / sp / "labels" / (name + ".txt")).write_text("\n".join(lines))
            kept += 1
        stats["images"] += kept
        print(f"   алынды: {kept} сурет (ақаусыз: {bg})")
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out), "train": "train/images", "val": "val/images", "names": dict(enumerate(TARGET))},
        allow_unicode=True))
    print("\nБарлығы:", stats)
    return stats


if __name__ == "__main__":
    out = Path(sys.argv[1])
    srcs = []
    for i, arg in enumerate(sys.argv[2:]):
        d, rule = arg.rsplit(":", 1)
        srcs.append((d, rule, f"ds{i}"))
    merge(out, srcs)
