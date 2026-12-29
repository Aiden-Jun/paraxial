import pytest

from paraxial.clues.scene import describe, locate
from paraxial.records import SceneItem


class Fake:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def ask(self, prompt, image, schema):
        self.calls += 1
        reply = self.replies.pop(0)
        return None if reply is None else schema.model_validate({"items": reply})


def test_three_calls_and_no_duplicates():
    fake = Fake([{"name": "Old Tower", "seen": "a"}], [{"name": "old tower", "seen": "b"}],
                [{"name": "yellow lines", "seen": "c", "kind": "road"}])
    assert [(i.kind, i.name) for i in describe(None, fake)] == [
        ("landmark", "Old Tower"), ("road", "yellow lines")]
    assert fake.calls == 3


def test_failed_call_keeps_the_others():
    assert [i.name for i in describe(None, Fake(None, [{"name": "Cafe X", "seen": ""}], []))] == ["Cafe X"]


def test_all_calls_failing_is_an_error():
    with pytest.raises(RuntimeError):
        describe(None, Fake(None, None, None))


class Finder:
    def __init__(self, *found, broken=False):
        self.found, self.broken, self.calls = found, broken, 0

    def ask(self, prompt, image, schema):
        self.calls += 1
        if self.broken:
            raise RuntimeError("down")
        return schema.model_validate({"boxes": [{"name": n, "bbox_2d": b} for n, b in self.found]})


def items(*names):
    return [SceneItem(kind="road", name=n, seen="") for n in names]


def test_clues_get_positions_measured_like_signs():
    # The model answers top-left, 0 to 1000. Signs are stored as x, y, width, height from the bottom left.
    [taxi] = locate(None, items("Yellow Taxi"), Finder(("yellow taxi", [100, 200, 300, 600]), ("Yellow Taxi", [0, 0, 9, 9])))
    assert taxi.box == pytest.approx((.1, .4, .2, .4))


@pytest.mark.parametrize("bad", [[1, 2, 3], [300, 0, 100, 50], [0, 0, 1000, 1000], [0, 0, 2000, 50]])
def test_unusable_positions_are_dropped(bad):
    assert locate(None, items("Taxi"), Finder(("Taxi", bad)))[0].box is None


def test_locating_never_costs_the_clues():
    assert locate(None, items("Taxi"), Finder(broken=True)) == items("Taxi")
    empty = Finder()
    assert locate(None, [], empty) == [] and empty.calls == 0
