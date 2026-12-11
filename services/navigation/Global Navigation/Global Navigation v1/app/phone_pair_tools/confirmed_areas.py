"""Geometry for explicitly confirmed walkable floor and destination areas."""
import math


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def _sub(a, b):
    return a[0]-b[0], a[1]-b[1]


class ConfirmedArea:
    def __init__(self, vertices):
        if not isinstance(vertices, list) or len(vertices) < 3:
            raise ValueError('A reviewed area needs three or more vertices.')
        self.points = tuple(tuple(p) for p in vertices)
        if (any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in self.points)
                or len(self.points) != len(set(self.points))):
            raise ValueError('A reviewed area needs unique finite XY vertices.')
        self.sides = tuple(zip(self.points, self.points[1:]+self.points[:1]))
        if abs(sum(_cross(a, b) for a, b in self.sides)) < 1e-8:
            raise ValueError('A reviewed area must enclose floor space.')
        self.bounds = tuple((min(v), max(v)) for v in zip(*self.points))

    def contains(self, point):
        x, y = point
        if any(not lo-1e-9 <= v <= hi+1e-9 for v, (lo, hi) in zip(point, self.bounds)):
            return False
        inside = False
        for a, b in self.sides:
            delta, offset = _sub(b, a), _sub(point, a)
            if (abs(_cross(delta, offset)) <= 1e-9
                    and sum(o*(o-d) for o,d in zip(offset, delta)) <= 1e-9):
                return True
            if (a[1] > y) != (b[1] > y) and x < a[0]+(y-a[1])*delta[0]/delta[1]:
                inside = not inside
        return inside

    def covers_segment(self, a, b):
        if not self.contains(a) or not self.contains(b):
            return False
        delta = _sub(b, a)
        squared = sum(v*v for v in delta)
        if squared < 1e-16:
            return True
        knots = {0., 1.}
        for first, last in self.sides:
            edge, offset = _sub(last, first), _sub(first, a)
            determinant = _cross(delta, edge)
            if abs(determinant) > 1e-10:
                t, u = _cross(offset, edge)/determinant, _cross(offset, delta)/determinant
                if 0 < t < 1 and -1e-9 <= u <= 1+1e-9:
                    knots.add(t)
            elif abs(_cross(offset, delta)) <= 1e-10:
                for endpoint in (first, last):
                    t = sum(v*d for v,d in zip(_sub(endpoint, a), delta))/squared
                    if 0 < t < 1:
                        knots.add(t)
        cuts = sorted(knots)
        return all(self.contains((a[0]+delta[0]*(lo+hi)/2, a[1]+delta[1]*(lo+hi)/2))
                   for lo, hi in zip(cuts, cuts[1:]))
