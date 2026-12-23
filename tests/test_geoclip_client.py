from pathlib import Path

import pytest
import torch
from PIL import Image

from paraxial.clients.geoclip import GeoGuesser


class FakeModel:
    def predict(self, path, top_k):
        assert Path(path).exists()
        self.path = path
        return torch.tensor([[25.1, 121.8], [51.5, -0.1]]), torch.tensor([.06, .02])


def test_scores_sum_to_one_and_temp_file_is_removed():
    model = FakeModel()
    out = GeoGuesser(lambda: model).guess(Image.new("RGB", (9, 9)), k=2)
    assert sum(p[2] for p in out) == pytest.approx(1)
    assert out[0] == (pytest.approx(25.1), pytest.approx(121.8), pytest.approx(.75))
    assert not Path(model.path).exists()
