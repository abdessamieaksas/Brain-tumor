from pathlib import Path
from fastapi import FastAPI

app = FastAPI()


@app.get("/")
@app.get("/api/health")
def health():
    return {"status": "ready" if (Path(__file__).resolve().parent.parent / "models/v2_resnet50_brain_tumor.pth").is_file() else "model_missing"}
