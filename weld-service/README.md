# Weld Defect Detection API — ЛР9, вариант 22

Микросервис неразрушающего контроля (NDT) дефектов сварных соединений.
Принимает рентгеновский снимок сварного шва и возвращает вердикт (БРАК/НОРМА),
координаты дефектных фрагментов (bbox в пикселях) и классы дефектов с уверенностью.

Модель: YOLOv11-сегментация (`m60.pt`), 13 классов дефектов.

## Структура

```
weld-service/
├── app/
│   ├── main.py            # Логика API (FastAPI)
│   └── models/m60.pt      # Сериализованный артефакт модели
├── Dockerfile             # python:3.12-slim, non-root, HEALTHCHECK
├── requirements.txt       # Пиннинг версий
├── .dockerignore
└── README.md
```

## Локальный запуск (без Docker)

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Документация Swagger: http://localhost:8000/docs
VScode
cd "C:\Users\osov9\Desktop\Интеллектуальные системы и технологии (Синельщиков А.В.)\LPR9\weld-service"
py -3.12 -m uvicorn app.main:app --host 127.0.0.1 --port 8000    
   
```

## Сборка и запуск в Docker

```bash
docker build -t weld-service:1.0.0 .
docker run -d --name weld-service -p 8000:8000 --restart unless-stopped weld-service:1.0.0
```

`--restart unless-stopped` — политика автоперезапуска при сбое контейнера (п. 3 контрольных вопросов).

## Проверка

```bash
# Health
curl http://localhost:8000/health

# Предсказание (рентгеновский кадр)
curl -X POST http://localhost:8000/predict -F "file=@weld_xray.jpg"

# Невалидный файл (ожидаем 422)
curl -X POST http://localhost:8000/predict -F "file=@not_image.txt"
```

Swagger UI: `http://localhost:8000/docs` — кнопка «Try it out» позволяет отправить кадр вручную.

## Эндпоинты

| Метод | Путь       | Назначение |
|-------|------------|------------|
| GET   | /health    | Проверка доступности сервиса и модели |
| POST  | /predict   | Приём снимка, возврат вердикта, bbox и классов дефектов |
| GET   | /docs      | Автодокументация Swagger UI |
