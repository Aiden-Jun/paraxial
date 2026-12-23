import pytest

from paraxial.geo import distance_km, group


def test_distance_across_date_line():
    assert distance_km((0, 179.9), (0, -179.9)) == pytest.approx(22.2, abs=0.2)


def test_group_merges_near_points_and_sums_weight():
    out = group([(25.108, 121.844, .5), (25.109, 121.845, .3), (51.5, -0.07, .2)], 2)
    assert [round(p[2], 2) for p in out] == [.8, .2]


def test_group_center_across_date_line():
    assert abs(group([(0, 179.99, .5), (0, -179.99, .5)], 25)[0][1]) > 179
