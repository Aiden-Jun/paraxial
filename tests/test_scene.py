import pytest

from paraxial.clues.scene import describe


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
