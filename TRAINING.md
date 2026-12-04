# JolScan моделін оқыту (Google Colab, тегін GPU)

## Ең оңай жол: дайын блокнот
1. [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → `training/JolScan_train_colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. roboflow.com-да тегін аккаунт ашып, API кілтін Colab-тың 🔑 **Secrets** бөліміне `ROBOFLOW_API_KEY` атымен қосыңыз.
4. Ұяшықтарды ретімен іске қосыңыз. Блокнот ашық датасеттерді (шұңқыр, жарық, люк, бу) жүктеп, 4 класқа біріктіреді, YOLOv8 оқытады және `jolscan_best.pt` файлын Drive-қа сақтайды.
5. Сол файлды қолданбаның `models/` папкасына салып, ескі `pothole_yolov8n.pt` файлын алып тастаңыз.

Төменде — қолмен жасау жолы және өз фотоларыңызды дайындау.

Қолданба `models/` папкасындағы кез келген YOLO `.pt` файлын өзі жүктейді.
Класс атаулары кілт сөз бойынша танылады:

| JolScan класы | Модельдегі атау (кез келгені) |
|---|---|
| Шұңқыр | `pothole`, `hole`, `D40` |
| Жол жарығы | `crack`, `D00`, `D10`, `D20` |
| Ашық/сынған люк | `manhole`, `sewer`, `hatch` |
| Люктен шыққан бу | `steam`, `smoke`, `vapor` |

## 1. Деректер жинау
1. **Дайын датасет:** Roboflow Universe сайтынан «pothole» немесе «road damage» датасетін **YOLOv8** форматында жүктеңіз. RDD2022 (Road Damage Detection) — жол ақауларының үлкен ашық датасеті.
2. **Өз суреттеріңіз:** Алматыда телефонмен 200–500 фото түсіріңіз: шұңқырлар, люктер, люктен шыққан бу (қыста таңертең жақсы көрінеді).
3. **Белгілеу:** Roboflow немесе CVAT-та әр ақауды тіктөртбұрышпен белгілеңіз. Класс атаулары: `pothole`, `crack`, `manhole`, `steam`.
4. Датасетті YOLOv8 форматында экспорттаңыз (ішінде `data.yaml` болады).

## 2. Colab-та оқыту
Colab → Runtime → Change runtime type → **T4 GPU**. Ұяшықтарға:

```python
!pip install ultralytics
from google.colab import drive
drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/jolscan_dataset.zip -d /content/ds
```

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")          # кіші әрі жылдам модель
model.train(data="/content/ds/data.yaml", epochs=60, imgsz=640, batch=16)
```

Оқыту 20–60 минут алады. Нәтиже: `runs/detect/train/weights/best.pt`.

```python
metrics = model.val()               # mAP50 көрсеткішін презентацияға жазыңыз
print(metrics.box.map50)
```

## 3. Қолданбаға қосу
1. `best.pt` файлын жүктеп алып, `models/` папкасына салыңыз.
2. Қолданбаны қайта іске қосыңыз (немесе `POST /api/reload-model`).
3. Жоғарғы оң жақта «ЖИ моделі: best.pt» жазуы шығады.

## Кеңестер
- Бу мен люк үшін дайын датасет аз, сондықтан өз фотоларыңыз маңызды: әр класқа кемінде 100 мысал.
- Түнгі және жаңбырлы кадрларды да қосыңыз.
- Қорғауда mAP50 мәнін және модель қате тапқан мысалдарды адал көрсетіңіз.
