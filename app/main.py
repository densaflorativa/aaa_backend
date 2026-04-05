from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.model import embedding_model


# загружаем модель один раз при старте, а не при каждом запросе
@asynccontextmanager
async def lifespan(app: FastAPI):
    embedding_model.load()
    yield


app = FastAPI(title="rubert-mini-frida Inference Service", lifespan=lifespan)


class EmbedRequest(BaseModel):
    text: str


class EmbedResponse(BaseModel):
    embedding: list[float]
    inference_ms: float
    dim: int


@app.get("/health")
def health():
    return {"status": "ok", "model": "sergeyzh/rubert-mini-frida"}


@app.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest):
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")

    embedding, inference_ms = embedding_model.embed(request.text)
    return EmbedResponse(embedding=embedding, inference_ms=inference_ms, dim=len(embedding))
