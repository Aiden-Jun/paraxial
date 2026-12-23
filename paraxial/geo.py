import math

Point = tuple[float, float]
Weighted = tuple[float, float, float]  # lat, lon, weight


def distance_km(a: Point, b: Point) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2
    h += math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(h)))


def center(points: list[Weighted]) -> Point:
    """Weighted middle, averaged in 3D so it works across the date line."""
    x = y = z = 0.0
    for lat, lon, weight in points:
        la, lo = math.radians(lat), math.radians(lon)
        x += weight * math.cos(la) * math.cos(lo)
        y += weight * math.cos(la) * math.sin(lo)
        z += weight * math.sin(la)
    if x == y == z == 0.0:
        return points[0][0], points[0][1]
    return math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x))


def group(points: list[Weighted], radius_km: float) -> list[Weighted]:
    """Merge points within radius_km of a heavier one. Heaviest group first."""
    clusters: list[list[Weighted]] = []
    for point in sorted(points, key=lambda p: -p[2]):
        for cluster in clusters:
            if distance_km(cluster[0][:2], point[:2]) <= radius_km:
                cluster.append(point)
                break
        else:
            clusters.append([point])
    merged = [(*center(c), sum(p[2] for p in c)) for c in clusters]
    return sorted(merged, key=lambda p: -p[2])
