from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import BaseModel

from paraxial.clients.ollama import Decider, OllamaDown, Vision, missing_models

PHOTO = Image.new("RGB", (3000, 1500), "gray")


class Reply(BaseModel):
    names: list[str]


class Fake:
    def __init__(self, replies=(), error=None):
        self.replies, self.error, self.calls = list(replies), error, []

    def chat(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return {"message": {"content": self.replies.pop(0)}}

    def systemone(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return SimpleNamespace(answers={k: SimpleNamespace(noul=.5) for k in kw["questions"]})

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model="qwen3.5:4b")])


def test_retries_bad_json_once_then_gives_up():
    fake = Fake(["nope", "still nope"])
    assert Vision("m", fake).ask("q", PHOTO, Reply) is None
    assert len(fake.calls) == 2


def test_retry_can_succeed_and_settings_are_sent():
    fake = Fake(["nope", '{"names": ["a"]}'])
    assert Vision("m", fake).ask("q", PHOTO, Reply).names == ["a"]
    call = fake.calls[0]
    assert call["think"] is False and call["options"]["temperature"] == 0
    assert call["format"] == Reply.model_json_schema()
    assert call["messages"][0]["images"][0].startswith(b"\x89PNG")


def test_decider_splits_over_64_questions():
    fake = Fake()
    answers = Decider("m", fake).ask({}, {f"q{i}": {"type": "noul"} for i in range(70)}, PHOTO)
    assert len(answers) == 70 and [len(c["questions"]) for c in fake.calls] == [64, 6]
    assert fake.calls[0]["images"][0].startswith(b"\x89PNG")


def test_connection_refused_is_ollama_down():
    for client in (Vision("m", Fake(error=ConnectionError())),):
        with pytest.raises(OllamaDown):
            client.ask("q", PHOTO, Reply)
    with pytest.raises(OllamaDown):
        Decider("m", Fake(error=ConnectionError())).ask({}, {"a": {"type": "noul"}})


def test_missing_models_gives_the_commands():
    s = SimpleNamespace(vision_model="qwen3.5:4b", decision_model="d3.1-nano")
    assert missing_models(s, Fake()) == ["ollama pull d3.1-nano"]
