# OCR Demo Project

A clean, minimal OCR demo server for resume/demo purposes. It uses Tornado and OpenCV to expose an HTTP API and perform simple contour-based text-region detection, returning demo text.

## Endpoints
- POST `/ocr/detect` with `image_url` or `image_base64`, optional `mode` (line/essay)
- GET `/health`

## Run locally
```bash
cd ocr_demo_project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app/server.py --port 8888
```

## Docker
```bash
docker build -t ocr-demo -f Dockerfile .
docker run -p 8888:8888 ocr-demo
```
