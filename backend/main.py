import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv(Path(__file__).parent.parent / ".env")
from fastapi.staticfiles import StaticFiles
from starlette.responses import PlainTextResponse, Response
from starlette.types import Scope


class NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response

from backend.demos.classification import router as classification_router
from backend.demos.decision_tree import router as decision_tree_router
from backend.demos.gradient_descent import router as gradient_descent_router
from backend.demos.anomaly_detection import router as anomaly_detection_router
from backend.demos.kmeans import router as kmeans_router
from backend.demos.overfitting import router as overfitting_router
from backend.demos.regularized_regression import router as regularized_regression_router
from backend.demos.regression import router as regression_router

app = FastAPI()

_version_file = Path(__file__).parent.parent / "version.ini"

@app.get("/version.ini")
async def get_version() -> PlainTextResponse:
    return PlainTextResponse(_version_file.read_text().strip())

app.include_router(regression_router, prefix="/api/regression")
app.include_router(overfitting_router, prefix="/api/overfitting")
app.include_router(classification_router, prefix="/api/classification")
app.include_router(decision_tree_router, prefix="/api/decision_tree")
app.include_router(gradient_descent_router, prefix="/api/gradient_descent")
app.include_router(regularized_regression_router, prefix="/api/regularized_regression")
app.include_router(kmeans_router, prefix="/api/kmeans")
app.include_router(anomaly_detection_router, prefix="/api/anomaly_detection")

_frontend = Path(__file__).parent.parent / "frontend"
_static_cls = NoCacheStaticFiles if os.getenv("NO_CACHE_STATIC", "1") == "1" else StaticFiles
app.mount("/", _static_cls(directory=_frontend, html=True), name="static")
