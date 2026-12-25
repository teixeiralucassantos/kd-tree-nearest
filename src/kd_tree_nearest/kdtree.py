"""A k-d tree - built from scratch - organizes points in
multidimensional space so the nearest point to a query can be
found in roughly O(log n) time on average, by recursively splitting
space with axis-aligned hyperplanes that alternate which
coordinate axis they split on at each tree depth.

## Why the splitting axis cycles through dimensions by depth,
rather than always splitting on the same axis

Splitting on only one axis (say, always x) would only ever
discriminate points by their x-coordinate, leaving every point with
the same x badly undivided regardless of how different their other
coordinates are. Cycling the axis (`depth % dimensions`) ensures
every dimension gets a turn dividing the space as the tree gets
deeper, so the partitioning actually narrows down a point's full
location in every dimension, not just one.

## Why nearest-neighbor search must still check the "other side"
of a splitting plane, not stop once it finds a point in the
matching half

Descending toward the half of space containing the query point
finds a good candidate quickly, but the true nearest point can
still be in the *other* half if it happens to be close to the
splitting plane - imagine a query point one unit to the left of the
plane, with a point one unit to the right of it: that point is
closer than anything found purely within the query's own half.
`_nearest` only skips the other side when the splitting plane
itself is already farther from the query than the best match found
so far - that specific distance comparison is what makes it safe to
prune a branch without missing a genuinely closer point.

## Why distances are compared as squared distances throughout,
not actual Euclidean distances

Comparing which of two points is closer gives the same answer
whether comparing actual distances or their squares, since both are
non-negative and squaring is monotonic - this avoids a square root
computation on every distance comparison made during the search,
which happens many times per query.
"""

from __future__ import annotations

__all__ = ["KDTree"]


class _Node:
    __slots__ = ("point", "left", "right")

    def __init__(self, point, left=None, right=None):
        self.point = point
        self.left = left
        self.right = right


def _squared_distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _build(points, depth, dimensions):
    if not points:
        return None

    axis = depth % dimensions
    points = sorted(points, key=lambda p: p[axis])
    mid = len(points) // 2

    return _Node(
        points[mid],
        _build(points[:mid], depth + 1, dimensions),
        _build(points[mid + 1:], depth + 1, dimensions),
    )


class KDTree:
    """A k-d tree over a fixed set of multidimensional points."""

    def __init__(self, points):
        self._points = [tuple(p) for p in points]
        self._dimensions = len(self._points[0]) if self._points else 0
        self._root = _build(self._points, 0, self._dimensions) if self._points else None

    def __len__(self):
        return len(self._points)

    def nearest(self, query):
        """Returns the point in the tree closest to `query` (a
        tuple of the same dimensionality). Raises `ValueError` if
        the tree is empty."""
        if self._root is None:
            raise ValueError("cannot query an empty tree")

        best = [None, float("inf")]

        def _search(node, depth):
            if node is None:
                return

            dist = _squared_distance(query, node.point)
            if dist < best[1]:
                best[0] = node.point
                best[1] = dist

            axis = depth % self._dimensions
            diff = query[axis] - node.point[axis]

            near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
            _search(near, depth + 1)

            if diff * diff < best[1]:
                _search(far, depth + 1)

        _search(self._root, 0)
        return best[0]

    def k_nearest(self, query, k):
        """Returns the `k` closest points to `query`, sorted by
        ascending distance."""
        if k > len(self._points):
            raise ValueError("k exceeds the number of points in the tree")

        heap = []

        def _search(node, depth):
            if node is None:
                return

            dist = _squared_distance(query, node.point)
            heap.append((dist, node.point))

            axis = depth % self._dimensions
            diff = query[axis] - node.point[axis]

            near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
            _search(near, depth + 1)

            current_kth = sorted(heap)[k - 1][0] if len(heap) >= k else float("inf")
            if diff * diff < current_kth:
                _search(far, depth + 1)

        _search(self._root, 0)
        heap.sort(key=lambda item: item[0])
        return [point for _, point in heap[:k]]
