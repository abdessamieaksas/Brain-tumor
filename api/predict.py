"""Same-origin Vercel Python function for the React MRI school demo."""

import base64
import io
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from model import Predictor, heatmap_overlay

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "models/v2_resnet50_brain_tumor.pth"
MAX_UPLOAD = 4 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 25_000_000
app = FastAPI(title="NeuroLens school demo")


@lru_cache(maxsize=1)
def model():
    return Predictor(CHECKPOINT)


@app.post("/")
@app.post("/api/predict")
async def predict(file: UploadFile = File(...), explain: bool = True):
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(415, "Upload a JPG or PNG image.")
    raw = await file.read(MAX_UPLOAD + 1)
    await file.close()
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Image must be smaller than 4 MB.")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
        image = image.convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Invalid image file.") from exc
    if not CHECKPOINT.is_file():
        raise HTTPException(503, "Model checkpoint was not included in the function bundle.")
    try:
        predictor = model()
        scores, cam = predictor.predict(image, explain=explain)
    except Exception as exc:
        raise HTTPException(500, "Model inference failed; check the function logs.") from exc
    overlay = None
    if cam is not None:
        buffer = io.BytesIO()
        heatmap_overlay(image, cam).save(buffer, format="PNG")
        overlay = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    index = max(range(len(scores)), key=scores.__getitem__)
    return {"prediction": predictor.classes[index],
            "scores": [{"label": label, "score": float(score)} for label, score in zip(predictor.classes, scores)],
            "heatmap": overlay}
