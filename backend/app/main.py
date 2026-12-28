import logging
from functools import lru_cache
from typing import Annotated

from anyio import fail_after, to_thread
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .config import BACKEND_DIR
from .services.answering import ChatTurn, PolicyAnswer, PolicyAnswerer, gemini_generators


logger = logging.getLogger(__name__)
app = FastAPI(title="FinBase Customer Support API", version="0.1.0")
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
CHAT_TIMEOUT_SECONDS = 65


class ChatRequest(BaseModel):
    question: Question
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    previous_question: Question | None = None


@lru_cache
def get_retriever():
    from .services.retriever import PolicyRetriever

    return PolicyRetriever(local_files_only=True)


@lru_cache
def get_answerer() -> PolicyAnswerer:
    classify, generate = gemini_generators()
    return PolicyAnswerer(get_retriever, classify, generate)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat", response_model=PolicyAnswer)
async def chat(request: ChatRequest) -> PolicyAnswer:
    try:
        with fail_after(CHAT_TIMEOUT_SECONDS):
            answerer = await to_thread.run_sync(get_answerer, abandon_on_cancel=True)
            return await answerer.answer(
                request.question, history=request.history, previous_question=request.previous_question
            )
    except TimeoutError:
        raise HTTPException(status_code=504, detail="The assistant took too long to reply. Please try again.") from None
    except Exception as exc:
        logger.warning("FinBase answer service failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="The policy assistant is temporarily unavailable. Please try again.",
        ) from None


frontend_dist = BACKEND_DIR.parent / "frontend" / "dist"
if (frontend_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
