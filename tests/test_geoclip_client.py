import pytest
import torch
from PIL import Image

from paraxial.clients.geoclip import GeoGuesser, _around, _views
from paraxial.geo import distance_km

RED, BLUE, GRAY = (255, 0, 0), (0, 0, 255), (90, 90, 90)
JIUFEN, LONDON, OCEAN = (25.1, 121.8), (51.5, -.1), (0., 0.)


class FakeEncoder:
    """Embeds a photo as its average color."""
    calls = 0

    def preprocess_image(self, images):
        self.seen = images
        return torch.stack([torch.tensor(i.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))).float() for i in images])

    def __call__(self, pixels):
        self.calls += 1
        return pixels / 255


class FakeModel:
    """Jiufen looks red, London looks blue and everywhere else is in between."""
    def __init__(self):
        self.image_encoder = FakeEncoder()
        self.logit_scale = torch.tensor(20.).log()
        self.gps_gallery = torch.tensor([JIUFEN, LONDON, OCEAN, (1., 1.), (2., 2.)])
        self.places = 0

    def location_encoder(self, points):
        self.places += len(points)
        looks = {JIUFEN: (1., 0, 0), LONDON: (0, 0, 1.)}
        return torch.tensor([looks.get(tuple(round(v, 1) for v in p), (1., 0, 1.)) for p in points.tolist()])


@pytest.fixture
def model():
    return FakeModel()


def photo(color, size=(9, 9)):
    return Image.new("RGB", size, color)


def test_guesses_are_best_first_and_sum_to_one(model):
    out = GeoGuesser(lambda: model).guess(photo(RED), k=3)
    assert out[0][:2] == pytest.approx(JIUFEN)
    assert sum(p[2] for p in out) == pytest.approx(1)
    assert out == sorted(out, key=lambda p: -p[2])
    assert len(GeoGuesser(lambda: model).guess(photo(RED))) == 5  # never more than the gallery holds


def test_compare_is_signed_and_ignores_the_other_points(model):
    guesser = GeoGuesser(lambda: model)
    right, wrong = guesser.compare(photo(RED), [JIUFEN, LONDON])
    assert 0 < right <= 1 and -1 <= wrong < 0
    assert guesser.compare(photo(RED), [LONDON]) == pytest.approx([wrong])
    assert guesser.compare(photo(RED), []) == []


def test_a_photo_that_fits_everywhere_alike_says_nothing(model):
    model.location_encoder = lambda points: torch.ones(len(points), 3)
    assert GeoGuesser(lambda: model).compare(photo(RED), [JIUFEN, LONDON]) == pytest.approx([0, 0], abs=1e-5)


def test_compare_looks_around_the_point_even_at_the_edges():
    for lat, lon in [(51.5, -.1), (90, 0), (0, 179.99)]:
        spots = _around(lat, lon)
        assert spots[0] == (lat, lon) and len(spots) == 17
        assert all(-90 <= a <= 90 and -180 <= b < 180 and distance_km((lat, lon), (a, b)) < 5.1 for a, b in spots)


def test_one_photo_is_embedded_once_and_the_gallery_only_once(model):
    guesser = GeoGuesser(lambda: model)
    guesser.guess(photo(RED))
    guesser.compare(photo(RED), [JIUFEN])
    assert model.image_encoder.calls == 1 and model.places == 5 + 17
    assert guesser.guess(photo(BLUE))[0][:2] == pytest.approx(LONDON)
    assert model.image_encoder.calls == 2 and model.places == 5 + 17


def test_wide_photos_keep_their_sides():
    image = photo(GRAY, (30, 10))
    image.paste(RED, (0, 0, 5, 10))
    image.paste(BLUE, (25, 0, 30, 10))
    views = _views(image)
    assert len(views) == 3 and all(v.size == (10, 10) for v in views)
    assert any(v.getpixel((0, 0)) == RED for v in views) and any(v.getpixel((9, 0)) == BLUE for v in views)
    assert len(_views(photo(GRAY))) == 1
