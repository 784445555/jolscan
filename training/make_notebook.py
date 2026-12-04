"""Builds JolScan_train_colab.ipynb (run: python make_notebook.py)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
merge_src = (HERE / "merge.py").read_text(encoding="utf-8")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


cells = [
    md("""
# JolScan — ЖИ моделін оқыту

Бұл блокнот ашық датасеттерді жүктеп, оларды 4 класқа біріктіреді және YOLOv8 моделін оқытады:

| Класс | Мағынасы |
|---|---|
| `pothole` | Шұңқыр |
| `crack` | Жол жарығы |
| `manhole` | Ашық / сынған люк |
| `steam` | Люктен шыққан бу |

**Бастамас бұрын:**
1. Жоғарғы мәзір: **Runtime → Change runtime type → T4 GPU**.
2. [roboflow.com](https://roboflow.com) сайтында тегін аккаунт ашып, **Settings → API Keys** бөлімінен кілтті алыңыз.
3. Colab-тың сол жағындағы 🔑 **Secrets** бөліміне `ROBOFLOW_API_KEY` атымен кілтті қосыңыз (кілтті кодқа жазбаңыз).

Содан кейін ұяшықтарды ретімен іске қосыңыз (Shift+Enter).
"""),
    code("""
!pip install -q ultralytics roboflow
import torch; print("GPU:", torch.cuda.is_available() and torch.cuda.get_device_name(0))
"""),
    md("## 1. Google Drive және Roboflow кілті"),
    code("""
from google.colab import drive, userdata
drive.mount('/content/drive')
try:
    API_KEY = userdata.get('ROBOFLOW_API_KEY')
except Exception:
    from getpass import getpass
    API_KEY = getpass('Roboflow API кілті: ')
"""),
    md("""
## 2. Датасеттер

Әр жол: `(workspace, project, ереже, нұсқа)`. Нұсқа `None` болса, ең соңғысы алынады.
Ереже класс атауларын JolScan класына айналдырады: `road` (шұңқыр/жарық), `manhole`, `steam`.
Датасет жүктелмесе, оны тізімнен алып тастауға не басқасын қосуға болады —
Roboflow Universe-тен (universe.roboflow.com) іздеңіз, workspace мен project атаулары сілтемеде тұр.
"""),
    code("""
DATASETS = [
    # Шұңқыр және жарық (RDD2022 негізінде)
    ("yolov8roaddamage", "rdd2022-lmhhm", "road", None),
    ("yolov8-study", "pothole-detection-rdd2022", "road", None),
    # Люктер: тек ашық / дұрыс жабылмаған / сынған люк алынады, қалыпты жабық люк алынбайды
    ("bits-gtqdp", "manhole_detection-wdc0v", "manhole", None),
    ("manhole-pqaet", "manhole-cover-detection-vpioj", "manhole", None),
    # Бу (дайын датасет аз, өз фотоларыңыз керек!)
    ("yiz", "steam-yolov8", "steam", None),
    ("tampere-university-a3ufm", "steam-detection-testing", "steam", None),
]
MAX_IMAGES_PER_DATASET = 2500   # үлкен датасет қалғандарын басып кетпеуі үшін
"""),
    code("""
from roboflow import Roboflow
rf = Roboflow(api_key=API_KEY)

def vnum(v):
    return int(str(getattr(v, 'version', v)).split('/')[-1])

downloaded = []
for ws, proj, rule, ver in DATASETS:
    try:
        p = rf.workspace(ws).project(proj)
        v = p.version(ver) if ver else max(p.versions(), key=vnum)
        loc = v.download('yolov8', location=f'/content/datasets/{proj}', overwrite=True).location
        downloaded.append((loc, rule, proj))
        print('✓', proj)
    except Exception as e:
        print(f'✗ {ws}/{proj} жүктелмеді: {e}')
print(f'\\nЖүктелді: {len(downloaded)} / {len(DATASETS)}')
"""),
    md("""
## 3. Өз фотоларыңыз (міндетті емес, бірақ өте маңызды)

Алматыда түсірген фотоларды Roboflow/CVAT-та белгілеп, **YOLOv8** форматында zip етіп экспорттаңыз.
Класс атаулары: `pothole`, `crack`, `manhole`, `steam`. Zip-ті Drive-қа салып, жолын төменде көрсетіңіз.
"""),
    code("""
import os, zipfile
OWN_ZIP = '/content/drive/MyDrive/jolscan_own.zip'   # жоқ болса, өткізіліп кетеді
if os.path.exists(OWN_ZIP):
    zipfile.ZipFile(OWN_ZIP).extractall('/content/datasets/own')
    downloaded.append(('/content/datasets/own', 'own', 'own'))
    print('✓ өз датасетіңіз қосылды')
else:
    print('Өз датасетіңіз жоқ — тек ашық датасеттер қолданылады')
"""),
    md("## 4. Біріктіру"),
    code("%%writefile merge.py\n" + merge_src),
    code("""
import shutil, merge
shutil.rmtree('/content/merged', ignore_errors=True)
stats = merge.merge('/content/merged', downloaded, max_images=MAX_IMAGES_PER_DATASET)
for c in merge.TARGET:
    if stats[c] < 100:
        print(f'⚠ {c}: тек {stats[c]} мысал — осы класқа өз фотоларыңызды қосыңыз')
"""),
    md("## 5. Оқыту (T4 GPU-да шамамен 30–90 минут)"),
    code("""
from ultralytics import YOLO
model = YOLO('yolov8n.pt')            # дәлірек керек болса: 'yolov8s.pt' (баяуырақ)
model.train(data='/content/merged/data.yaml', epochs=50, imgsz=640, batch=16,
            patience=15, project='/content/runs', name='jolscan', exist_ok=True)
"""),
    md("## 6. Нәтиже: дәлдік (mAP50) және мысалдар"),
    code("""
best = YOLO('/content/runs/jolscan/weights/best.pt')
m = best.val(data='/content/merged/data.yaml')
print('mAP50 (барлығы):', round(m.box.map50, 3))
for i, c in enumerate(merge.TARGET):
    try:
        print(f'  {c:8} mAP50 = {m.box.maps[i]:.3f}')
    except Exception:
        pass
"""),
    code("""
import glob, random
from IPython.display import Image, display
imgs = random.sample(glob.glob('/content/merged/val/images/*'), 6)
for r in best.predict(imgs, conf=0.35, save=True, project='/content/pred', name='x', exist_ok=True):
    pass
for f in sorted(glob.glob('/content/pred/x/*'))[:6]:
    display(Image(filename=f, width=480))
"""),
    md("## 7. Сақтау\n\n`jolscan_best.pt` файлын JolScan қолданбасының `models/` папкасына салыңыз (ескі `.pt` файлын алып тастаңыз)."),
    code("""
shutil.copy('/content/runs/jolscan/weights/best.pt', '/content/drive/MyDrive/jolscan_best.pt')
print('Drive-қа сақталды: MyDrive/jolscan_best.pt')
from google.colab import files
files.download('/content/runs/jolscan/weights/best.pt')
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = HERE / "JolScan_train_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
