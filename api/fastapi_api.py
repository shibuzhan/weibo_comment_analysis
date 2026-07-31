"""FastAPI service exposing every classifier through a consistent JSON API."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from api.api_fun import MODEL_NAMES, predict


STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="评论情感分类 API",
    description="所有接口均接收 JSON：{\"text\": \"待分类文本\"}",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="待分类的中文文本")


@app.get("/", include_in_schema=False)
def frontend():
    """Serve the comment-analysis page and its relative API calls."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/models")
def list_models():
    """Return all model identifiers accepted by the prediction endpoint."""
    return {"models": MODEL_NAMES}


async def _call_predict(request: PredictRequest, model_name: str):
    try:
        return await run_in_threadpool(predict, request.model_dump(), model_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"模型文件不存在：{exc.filename}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{model_name} 调用失败：{exc}") from exc


@app.post("/predict")
async def predict_rf(request: PredictRequest):
    """Classroom-compatible default endpoint; it uses the random-forest model."""
    return await _call_predict(request, "rf")


@app.post("/predict/{model_name}")
async def predict_by_model(model_name: str, request: PredictRequest):
    """Call a model listed by GET /models, for example /predict/bert."""
    return await _call_predict(request, model_name)


if __name__ == "__main__":
    uvicorn.run("api.fastapi_api:app", host="0.0.0.0", port=8000, reload=False)
