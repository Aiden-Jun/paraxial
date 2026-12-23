"""Local models served by Ollama: one that sees, one that decides."""

import io
from typing import Any, TypeVar

import httpx
import ollama
from PIL import Image
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
LONG_SIDE = 1280
MAX_QUESTIONS = 64


class OllamaDown(RuntimeError):
    def __init__(self):
        super().__init__("Ollama isn't running. Open the Ollama app, then try again.")


def _png(image: Image.Image) -> bytes:
    small = image.copy()
    small.thumbnail((LONG_SIDE, LONG_SIDE))
    out = io.BytesIO()
    small.save(out, "PNG")
    return out.getvalue()


def _call(method, **kwargs):
    try:
        return method(**kwargs)
    except (ConnectionError, httpx.ConnectError) as error:
        raise OllamaDown() from error


def _client():
    return ollama.Client(timeout=180)


class Vision:
    def __init__(self, model: str, client=None):
        self.model, self.client = model, client or _client()

    def ask(self, prompt: str, image: Image.Image | None, schema: type[T]) -> T | None:
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if image is not None:
            message["images"] = [_png(image)]
        for _ in range(2):
            reply = _call(
                self.client.chat, model=self.model, messages=[message], think=False,
                format=schema.model_json_schema(),
                options={"temperature": 0, "num_ctx": 8192, "num_predict": 1200},
            )
            try:
                return schema.model_validate_json(reply["message"]["content"])
            except ValidationError:
                continue
        return None


class Decider:
    def __init__(self, model: str, client=None):
        self.model, self.client = model, client or _client()

    def ask(self, state: dict, questions: dict[str, dict],
            image: Image.Image | None = None) -> dict[str, Any] | None:
        images = [_png(image)] if image is not None else None
        names, answers = list(questions), {}
        for start in range(0, len(names), MAX_QUESTIONS):
            batch = {n: questions[n] for n in names[start:start + MAX_QUESTIONS]}
            try:
                reply = _call(self.client.systemone, model=self.model, state=state,
                              questions=batch, images=images)
            except ollama.ResponseError:
                return None
            answers.update(reply.answers)
        return answers


def missing_models(settings, client=None) -> list[str]:
    """Commands for the models that still need downloading."""
    installed = {m.model for m in _call((client or _client()).list).models}
    wanted = (settings.vision_model, settings.decision_model)
    return [f"ollama pull {m}" for m in wanted
            if m not in installed and f"{m}:latest" not in installed]
