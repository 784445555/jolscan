"""Defect detection with a YOLO model from the models/ folder.

Drop any Ultralytics YOLO weights file (*.pt) into models/. The class names
of the model are mapped to JolScan classes by keyword, so a model trained on
"pothole", "crack", "manhole", "steam" works without code changes.
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

CLASSES = {
    "pothole": "Шұңқыр",
    "crack": "Жол жарығы",
    "manhole": "Ашық/сынған люк",
    "steam": "Люктен шыққан бу",
}
COLORS = {  # BGR
    "pothole": (46, 87, 228),
    "crack": (5, 183, 242),
    "manhole": (84, 74, 61),
    "steam": (143, 157, 42),
}
KEYWORDS = {
    "pothole": ["pothole", "pit", "hole", "d40"],
    "crack": ["crack", "d00", "d10", "d20"],
    "manhole": ["manhole", "sewer", "lid", "hatch"],
    "steam": ["steam", "smoke", "vapor", "vapour", "fog"],
}
CONF_THRESHOLD = 0.35


def map_class(name: str):
    n = name.lower()
    for cls, words in KEYWORDS.items():
        if any(w in n for w in words):
            return cls
    return None


def severity(cls, box, shape):
    h, w = shape[:2]
    ratio = ((box[2] - box[0]) * (box[3] - box[1])) / float(w * h)
    if cls in ("steam", "manhole"):
        return "high"
    if cls == "pothole":
        return "high" if ratio > 0.04 else "medium" if ratio > 0.01 else "low"
    return "medium" if ratio > 0.05 else "low"


class Detector:
    def __init__(self):
        self.model = None
        self.model_name = None
        self.error = None
        self.class_map = {}
        self.load()

    def load(self):
        weights = sorted(MODELS.glob("*.pt"))
        if not weights:
            self.error = "models/ папкасында .pt файлы жоқ"
            return
        try:
            from ultralytics import YOLO

            self.model = YOLO(str(weights[0]))
            self.model_name = weights[0].name
            self.class_map = {i: map_class(n) for i, n in self.model.names.items()}
            self.error = None
            self.model.predict(np.zeros((640, 640, 3), np.uint8), verbose=False)  # warm-up: first real call is fast
        except Exception as e:  # keep the app usable without a model
            self.model, self.error = None, f"Модель жүктелмеді: {e}"

    @property
    def ready(self):
        return self.model is not None

    def info(self):
        return {
            "ready": self.ready,
            "model": self.model_name,
            "error": self.error,
            "classes": sorted({c for c in self.class_map.values() if c}),
            "all_names": dict(self.model.names) if self.ready else {},
        }

    def detect(self, img: np.ndarray):
        """Return a list of {cls, conf, box, severity} for one BGR image."""
        if not self.ready:
            return []
        res = self.model.predict(img, conf=CONF_THRESHOLD, verbose=False)[0]
        out = []
        for b in res.boxes:
            cls = self.class_map.get(int(b.cls[0]))
            if not cls:
                continue
            box = [float(v) for v in b.xyxy[0].tolist()]
            out.append({"cls": cls, "conf": round(float(b.conf[0]), 3), "box": box,
                        "severity": severity(cls, box, img.shape)})
        return out

    @staticmethod
    def draw(img: np.ndarray, dets):
        canvas = img.copy()
        t = max(2, int(min(img.shape[:2]) / 300))
        for d in dets:
            x1, y1, x2, y2 = map(int, d["box"])
            color = COLORS[d["cls"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, t)
            label = f"{d['cls']} {d['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t / 2, t)
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(canvas, label, (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t / 2,
                        (255, 255, 255), t)
        return canvas
