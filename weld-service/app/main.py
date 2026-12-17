"""
Микросервис неразрушающего контроля дефектов сварных соединений (Вариант 22, ЛР9).

Model-as-a-Service: приём рентгеновского кадра сварного шва через POST,
инференс YOLOv11-сегментации, возврат вердикта (БРАК/НОРМА), координат
дефектных фрагментов и классов дефектов в формате JSON.
"""

import io
import logging
import os
import time
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from ultralytics import YOLO

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(os.path.dirname(__file__), "models", "m60.pt"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))
IMGSZ = int(os.getenv("IMGSZ", "1152"))
MAX_IMAGE_BYTES = 15 * 1024 * 1024
ALLOWED_CONTENT_TYPES = ("image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp")

CLASS_NAMES = {
    0: "пора",
    1: "включение",
    2: "подрез",
    3: "прожог",
    4: "трещина",
    5: "наплыв",
    6: "эталон1",
    7: "эталон2",
    8: "эталон3",
    9: "пора-скрытая",
    10: "утяжина",
    11: "несплавление",
    12: "непровар корня",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("weld-service")

model = None


def load_model() -> None:
    """Предзагрузка модели при старте сервиса (устранение холодного старта)."""
    global model
    logger.info("Загрузка модели из %s ...", MODEL_PATH)
    t0 = time.perf_counter()
    model = YOLO(MODEL_PATH)
    logger.info("Модель загружена за %.2f с, классов: %d", time.perf_counter() - t0, len(model.names))


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Загрузка модели до начала приёма запросов."""
    load_model()
    yield
    global model
    model = None


app = FastAPI(
    title="Weld Defect Detection API",
    description=(
        "Микросервис неразрушающего контроля дефектов сварных соединений (ЛР9, вариант 22).\n\n"
        "Принимает рентгеновский снимок сварного шва (multipart/form-data) и возвращает\n"
        "вердикт о годности изделия (БРАК/НОРМА), координаты дефектных фрагментов\n"
        "(bounding box в пикселях исходного кадра) и классы дефектов с уровнем уверенности.\n\n"
        "Модель: YOLOv11-сегментация, 13 классов дефектов сварки."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    """Liveness/Readiness-проба: проверка доступности загруженной модели."""
    return {
        "status": "healthy" if model is not None else "starting",
        "model_loaded": model is not None,
        "model_file": os.path.basename(MODEL_PATH),
        "num_classes": len(CLASS_NAMES),
        "conf_threshold": CONF_THRESHOLD,
    }


def _validate_upload(file: UploadFile) -> None:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Неподдерживаемый тип файла: {file.content_type}. Ожидается изображение ({', '.join(ALLOWED_CONTENT_TYPES)}).",
        )


def run_inference(image: Image.Image) -> dict:
    t0 = time.perf_counter()
    results = model.predict(source=image, task="segment", imgsz=IMGSZ, conf=CONF_THRESHOLD, verbose=False)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    result = results[0]
    boxes = result.boxes
    defects = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        xyxy = [round(float(v), 2) for v in boxes.xyxy[i].tolist()]
        defects.append(
            {
                "class_id": cls_id,
                "class_name": CLASS_NAMES.get(cls_id, model.names.get(cls_id, str(cls_id))),
                "confidence": round(float(boxes.conf[i].item()), 4),
                "bbox_xyxy": {"x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3]},
            }
        )

    defects.sort(key=lambda d: d["confidence"], reverse=True)
    verdict = "БРАК" if defects else "НОРМА"
    return {
        "verdict": verdict,
        "defects_count": len(defects),
        "defects": defects,
        "inference_time_ms": round(inference_ms, 2),
        "model": os.path.basename(MODEL_PATH),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(..., description="Рентгеновский снимок сварного шва (JPEG/PNG/BMP/TIFF)")):
    """Загрузка рентгеновского кадра, возврат координат дефектов и классов."""
    req_start = time.perf_counter()
    payload = await file.read()
    if len(payload) == 0:
        raise HTTPException(status_code=422, detail="Получен пустой файл.")
    if len(payload) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=422, detail=f"Файл слишком большой ({len(payload)} байт). Лимит: {MAX_IMAGE_BYTES} байт.")
    _validate_upload(file)

    try:
        image = Image.open(io.BytesIO(payload))
        image = image.convert("RGB")
    except Exception:
        raise HTTPException(status_code=422, detail="Не удалось декодировать изображение. Отправьте корректный JPEG/PNG/BMP/TIFF-снимок.")

    try:
        result = run_inference(image)
    except Exception as e:
        logger.exception("Ошибка инференса")
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка инференса: {e}")

    result["filename"] = file.filename
    result["image_size"] = {"width": image.width, "height": image.height}
    total_ms = (time.perf_counter() - req_start) * 1000.0
    result["total_time_ms"] = round(total_ms, 2)

    logger.info(
        "POST /predict | file=%s | size=%dx%d | verdict=%s | defects=%d | infer=%.1f ms | total=%.1f ms",
        file.filename,
        image.width,
        image.height,
        result["verdict"],
        result["defects_count"],
        result["inference_time_ms"],
        total_ms,
    )
    return JSONResponse(content=result)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Необработанное исключение")
    return JSONResponse(status_code=500, content={"error": "Internal Server Error", "detail": str(exc)})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
