from types import SimpleNamespace as N

from paraxial.records import Clues
from paraxial.triage import triage


class Fake:
    def __init__(self, reply):
        self.reply = reply

    def ask(self, state, questions, image):
        return self.reply


def choice(name, p):
    return N(choice=name, probabilities={name: p})


def test_low_confidence_becomes_unknown():
    t = triage(None, Clues(), Fake({
        "indoor": N(noul=.1), "landmark": N(noul=.9), "setting": choice("urban", .8),
        "driving": choice("left", .4), "daylight": choice("day", .9), "weather": choice("clear", .6)}))
    assert (t.setting, t.driving, t.daylight, t.indoor) == ("urban", "unknown", "day", .1)


def test_none_when_model_fails():
    assert triage(None, Clues(), Fake(None)) is None
