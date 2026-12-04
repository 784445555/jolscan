"""JolScan MVP: AI road-defect monitoring. Run: python -m uvicorn app.main:app"""
import json
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import ExifTags, Image

from . import db
from .detector import CLASSES, Detector

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "data" / "media"
MEDIA.mkdir(parents=True, exist_ok=True)

SOURCES = ["Автобус", "Полиция", "Жедел жәрдем", "Дрон", "Тұрғын"]
SEVERITY_KK = {"low": "төмен", "medium": "орташа", "high": "жоғары"}

app = FastAPI(title="JolScan")
db.init()
detector = Detector()


# ---------- helpers ----------
def save_img(img: np.ndarray, prefix: str) -> str:
    name = f"{prefix}_{uuid.uuid4().hex[:10]}.jpg"
    h, w = img.shape[:2]
    if max(h, w) > 1600:  # keep media small
        s = 1600 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
    cv2.imwrite(str(MEDIA / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return f"/media/{name}"


def read_upload(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Суретті оқу мүмкін болмады")
    return img


def exif_gps(path: Path):
    """Return (lat, lon) from photo EXIF or None."""
    try:
        exif = Image.open(path).getexif()
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        if not gps:
            return None

        def conv(v, ref):
            d, m, s = (float(x) for x in v)
            val = d + m / 60 + s / 3600
            return -val if ref in ("S", "W") else val

        return conv(gps[2], gps[1]), conv(gps[4], gps[3])
    except Exception:
        return None


def point_on_route(route, t):
    """Point at fraction t (0..1) of the route length."""
    if len(route) == 1:
        return route[0]
    segs = [db.distance_m(*route[i], *route[i + 1]) for i in range(len(route) - 1)]
    total = sum(segs) or 1
    target = t * total
    for i, L in enumerate(segs):
        if target <= L or i == len(segs) - 1:
            f = 0 if L == 0 else min(1, target / L)
            (a1, o1), (a2, o2) = route[i], route[i + 1]
            return a1 + (a2 - a1) * f, o1 + (o2 - o1) * f
        target -= L
    return route[-1]


def register(dets, img, lat, lon, source):
    """Store detections of one frame; return per-detection results."""
    if not dets:
        return None, []
    url = save_img(detector.draw(img, dets), "det")
    out = []
    for d in dets:
        defect_id, merged = db.upsert(d["cls"], d["severity"], lat, lon, d["conf"], source, url)
        out.append({**d, "defect_id": defect_id, "merged": merged, "label": CLASSES[d["cls"]]})
    return url, out


def need_model():
    if not detector.ready:
        raise HTTPException(409, "ЖИ моделі жүктелмеген. models/ папкасына .pt файлын салып, қайта іске қосыңыз.")


def check_source(source):
    if source not in SOURCES:
        raise HTTPException(400, "Белгісіз дерек көзі")


# ---------- API ----------
@app.get("/api/status")
def status():
    return {**detector.info(), "labels": CLASSES, "sources": SOURCES}


@app.get("/api/defects")
def defects():
    return db.list_defects()


@app.post("/api/analyze/photo")
async def analyze_photo(files: list[UploadFile] = File(...), lat: float | None = Form(None),
                        lon: float | None = Form(None), source: str = Form("Автобус")):
    need_model()
    check_source(source)
    results = []
    for f in files:
        data = await f.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(data)
        gps = exif_gps(Path(tmp.name))
        Path(tmp.name).unlink(missing_ok=True)
        if gps is None and (lat is None or lon is None):
            results.append({"file": f.filename, "error": "Суретте GPS жоқ. Картадан нүкте таңдаңыз."})
            continue
        plat, plon = gps if gps else (lat, lon)
        img = read_upload(data)
        url, dets = register(detector.detect(img), img, plat, plon, source)
        results.append({"file": f.filename, "gps_from_photo": gps is not None, "lat": plat, "lon": plon,
                        "detections": dets, "annotated": url})
    return {"results": results}


@app.post("/api/analyze/video")
async def analyze_video(file: UploadFile = File(...), route: str = Form(...),
                        source: str = Form("Автобус"), every_sec: float = Form(1.0)):
    need_model()
    check_source(source)
    try:
        pts = [(float(a), float(b)) for a, b in json.loads(route)]
    except Exception:
        raise HTTPException(400, "Маршрут дұрыс емес")
    if not pts:
        raise HTTPException(400, "Картада маршрут нүктелерін белгілеңіз")
    suffix = Path(file.filename or "v.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
    cap = cv2.VideoCapture(tmp.name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, int(fps * max(0.2, every_sec)))
    frames, found, new_ids, all_ids = 0, [], set(), set()
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                frames += 1
                lat, lon = point_on_route(pts, idx / max(1, total - 1))
                url, regs = register(detector.detect(frame), frame, lat, lon, source)
                for r in regs:
                    all_ids.add(r["defect_id"])
                    if not r["merged"]:
                        new_ids.add(r["defect_id"])
                    found.append({"t": round(idx / fps, 1), "image": url, **r})
        idx += 1
    cap.release()
    Path(tmp.name).unlink(missing_ok=True)
    return {"frames_analyzed": frames, "duration_s": round(total / fps, 1), "detections": len(found),
            "defects": len(all_ids), "new_defects": len(new_ids), "items": found[:200]}


@app.post("/api/defects/manual")
async def manual(lat: float = Form(...), lon: float = Form(...), cls: str = Form(...),
                 severity: str = Form("medium"), note: str = Form(""), source: str = Form("Тұрғын"),
                 photo: UploadFile | None = File(None)):
    if cls not in CLASSES or severity not in SEVERITY_KK:
        raise HTTPException(400, "Ақау түрі не қауіп деңгейі дұрыс емес")
    check_source(source)
    url = None
    if photo is not None and photo.filename:
        url = save_img(read_upload(await photo.read()), "man")
    defect_id, merged = db.upsert(cls, severity, lat, lon, None, source, url, note or None)
    return {"defect_id": defect_id, "merged": merged}


@app.post("/api/defects/{defect_id}/status")
def change_status(defect_id: int, status: str = Form(...)):
    if status not in ("new", "sent", "fixed"):
        raise HTTPException(400, "Белгісіз мәртебе")
    if not db.get(defect_id):
        raise HTTPException(404, "Ақау табылмады")
    db.set_status(defect_id, status)
    return db.get(defect_id)


@app.post("/api/defects/{defect_id}/verify")
async def verify(defect_id: int, photo: UploadFile = File(...)):
    """New photo of the same spot: if the defect is gone, close it."""
    need_model()
    d = db.get(defect_id)
    if not d:
        raise HTTPException(404, "Ақау табылмады")
    img = read_upload(await photo.read())
    dets = [x for x in detector.detect(img) if x["cls"] == d["cls"]]
    url = save_img(detector.draw(img, dets), "chk")
    if dets:
        db.touch(defect_id, url)
        return {"fixed": False, "image": url, "message": "Ақау әлі бар — өтінім ашық қалады", "defect": db.get(defect_id)}
    db.set_status(defect_id, "fixed")
    return {"fixed": True, "image": url, "message": "Ақау табылмады — жөнделді деп белгіленді", "defect": db.get(defect_id)}


@app.delete("/api/defects/{defect_id}")
def remove(defect_id: int):
    db.delete(defect_id)
    return {"ok": True}


@app.get("/api/defects/{defect_id}/appeal")
def appeal(defect_id: int):
    d = db.get(defect_id)
    if not d:
        raise HTTPException(404, "Ақау табылмады")
    link = f"https://2gis.kz/almaty/geo/{d['lon']:.6f},{d['lat']:.6f}"
    text = (
        f"Алматы қаласы әкімдігіне / 109 бірыңғай байланыс орталығына\n\n"
        f"ӨТІНІМ № JS-{d['id']:05d}\n"
        f"Күні: {datetime.now():%d.%m.%Y}\n\n"
        + ("JolScan жүйесі жолда ақау анықтады:\n" if d["confidence"] is not None
           else "JolScan жүйесінде тұрғын хабарламасы бойынша жолдағы ақау тіркелді:\n")
        + f"• Ақау түрі: {CLASSES[d['cls']]}\n"
        f"• Қауіп деңгейі: {SEVERITY_KK[d['severity']]}\n"
        f"• Координаттар: {d['lat']:.6f}, {d['lon']:.6f}\n"
        f"• Картада: {link}\n"
        f"• Алғаш анықталды: {d['first_seen'].replace('T', ' ')}\n"
        f"• Тіркелу саны: {d['hits']} рет (соңғысы {d['last_seen'].replace('T', ' ')})\n"
        f"• Дерек көзі: {d['source'] or '—'}\n"
        + (f"• Ескертпе: {d['note']}\n" if d.get("note") else "")
        + "\nАқауды жою бойынша шара қабылдауды сұраймыз. Жөндеуден кейін жүйе "
        "нәтижені автоматты түрде тексереді.\n\nJolScan — ЖИ арқылы жолдарды бақылау жүйесі"
    )
    return {"text": text, "image": d["image"], "link": link}


@app.get("/api/stats")
def stats():
    rows = db.list_defects()
    by = lambda k: {v: sum(1 for r in rows if r[k] == v) for v in sorted({r[k] for r in rows})}
    fixed = [r for r in rows if r["status"] == "fixed" and r["fixed_at"]]
    hours = [(datetime.fromisoformat(r["fixed_at"]) - datetime.fromisoformat(r["first_seen"])).total_seconds() / 3600
             for r in fixed]
    return {"total": len(rows), "by_class": by("cls"), "by_status": by("status"), "by_severity": by("severity"),
            "by_source": by("source"), "sightings": sum(r["hits"] for r in rows),
            "avg_fix_hours": round(sum(hours) / len(hours), 1) if hours else None}


@app.post("/api/reload-model")
def reload_model():
    detector.load()
    return detector.info()


app.mount("/media", StaticFiles(directory=MEDIA), name="media")
app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
