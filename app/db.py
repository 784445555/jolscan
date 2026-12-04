"""SQLite storage for defects and their sightings."""
import math
import sqlite3
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB_PATH = DATA / "jolscan.db"

MERGE_RADIUS_M = 20  # one defect seen several times stays one record
SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


def now():
    return datetime.now().isoformat(timespec="seconds")


def connect():
    DATA.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init():
    with connect() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS defects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cls TEXT NOT NULL,
                severity TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'new',
                confidence REAL,
                hits INTEGER NOT NULL DEFAULT 1,
                source TEXT,
                image TEXT,
                note TEXT,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                sent_at TEXT,
                fixed_at TEXT
            );
            CREATE TABLE IF NOT EXISTS sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                defect_id INTEGER NOT NULL REFERENCES defects(id) ON DELETE CASCADE,
                ts TEXT NOT NULL,
                source TEXT,
                confidence REAL,
                image TEXT
            );
            """
        )


def distance_m(lat1, lon1, lat2, lon2):
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def find_open_nearby(con, cls, lat, lon, radius=MERGE_RADIUS_M):
    best, best_d = None, radius
    for row in con.execute("SELECT * FROM defects WHERE cls=? AND status!='fixed'", (cls,)):
        d = distance_m(lat, lon, row["lat"], row["lon"])
        if d <= best_d:
            best, best_d = row, d
    return best


def upsert(cls, severity, lat, lon, confidence, source, image, note=None):
    """Add a sighting; merge into an open defect of the same class nearby."""
    ts = now()
    with connect() as con:
        row = find_open_nearby(con, cls, lat, lon)
        if row:
            sev = severity if SEVERITY_RANK[severity] > SEVERITY_RANK[row["severity"]] else row["severity"]
            better = (confidence or 0) > (row["confidence"] or 0)
            con.execute(
                "UPDATE defects SET hits=hits+1, last_seen=?, severity=?, confidence=?, image=? WHERE id=?",
                (ts, sev, max(confidence or 0, row["confidence"] or 0),
                 image if better and image else row["image"], row["id"]),
            )
            defect_id, merged = row["id"], True
        else:
            cur = con.execute(
                "INSERT INTO defects (cls, severity, lat, lon, confidence, source, image, note, first_seen, last_seen)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (cls, severity, lat, lon, confidence, source, image, note, ts, ts),
            )
            defect_id, merged = cur.lastrowid, False
        con.execute(
            "INSERT INTO sightings (defect_id, ts, source, confidence, image) VALUES (?,?,?,?,?)",
            (defect_id, ts, source, confidence, image),
        )
    return defect_id, merged


def list_defects():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM defects ORDER BY id DESC")]


def get(defect_id):
    with connect() as con:
        r = con.execute("SELECT * FROM defects WHERE id=?", (defect_id,)).fetchone()
        return dict(r) if r else None


def set_status(defect_id, status):
    field = {"sent": "sent_at", "fixed": "fixed_at"}.get(status)
    with connect() as con:
        if field:
            con.execute(f"UPDATE defects SET status=?, {field}=? WHERE id=?", (status, now(), defect_id))
        else:
            con.execute("UPDATE defects SET status=?, sent_at=NULL, fixed_at=NULL WHERE id=?", (status, defect_id))


def touch(defect_id, image=None):
    with connect() as con:
        con.execute("UPDATE defects SET hits=hits+1, last_seen=? WHERE id=?", (now(), defect_id))
        con.execute("INSERT INTO sightings (defect_id, ts, source, image) VALUES (?,?,?,?)",
                    (defect_id, now(), "Тексеру", image))


def delete(defect_id):
    with connect() as con:
        con.execute("DELETE FROM sightings WHERE defect_id=?", (defect_id,))
        con.execute("DELETE FROM defects WHERE id=?", (defect_id,))
