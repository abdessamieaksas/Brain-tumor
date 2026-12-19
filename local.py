"""Local equivalent of the two Vercel file routes."""
from fastapi import FastAPI
from api.predict import predict
from api.health import health

app = FastAPI()
app.add_api_route("/api/predict", predict, methods=["POST"])
app.add_api_route("/api/health", health, methods=["GET"])
