"""What each model said, so people can see how an answer came about."""

import re
from collections.abc import Callable

from pydantic import BaseModel


LABELS = {"indoor": "Indoors", "landmark": "Famous landmark", "setting": "Area", "driving": "Traffic side",
          "daylight": "Time of day", "weather": "Weather"}
RATING = re.compile(r"A photo shows: (.+?) \(.*in or near (.+), where traffic", re.S)


class Note(BaseModel):
    who: str  # the model or tool
    said: list[str]


class Heard:
    """A model that also reports every reply. Its answers are unchanged."""

    def __init__(self, model, who: str, tell: Callable[[Note], None]):
        self._model, self._who, self._tell = model, who, tell

    def __getattr__(self, name):
        return getattr(self._model, name)

    def ask(self, first, second, *rest):
        reply = self._model.ask(first, second, *rest)
        # The vision model gets a prompt, the decision model a set of typed questions.
        said = _spoken(reply) if isinstance(first, str) else _decided(second, reply)
        self._tell(Note(who=self._who, said=said))
        return reply


def _spoken(reply: BaseModel | None) -> list[str]:
    if reply is None:
        return ["Gave no usable answer"]
    lines = []
    for value in reply.model_dump().values():
        for entry in value if isinstance(value, list) else [value]:
            lines.append(_entry(entry) if isinstance(entry, dict) else str(entry))
    return lines or ["Nothing found"]


def _entry(e: dict) -> str:
    if "country" in e:
        return f"{', '.join(e[k] for k in ('city', 'region', 'country') if e.get(k))}: {e.get('reason', '')}"
    if "bbox_2d" in e:
        return f"{e['name']}: box at {', '.join(f'{v:g}' for v in e['bbox_2d'])} (out of 1000)"
    return f"{e.get('name', '')}: {e.get('seen', '')}"


def _decided(questions: dict[str, dict], answers: dict | None) -> list[str]:
    if answers is None:
        return ["Gave no usable answer"]
    lines = []
    for name, q in questions.items():
        a = answers.get(name)
        if a is None:
            continue
        if q["type"] == "noul":
            said = f"{a.noul:.0%}"
        elif q["type"] == "choice":
            said = f"{a.choice} ({a.probabilities.get(a.choice, 0):.0%})"
        else:
            level = max(0, min(len(q["criteria"]) - 1, round(a.score)))
            said = q["criteria"][level]
            if about := RATING.match(q["instructions"]):
                name = f"{about[1]}, for {about[2]}"
        lines.append(f"{LABELS.get(name, name)}: {said}")
    return lines
