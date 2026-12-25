# kd-tree-nearest

A k-d tree - built entirely from scratch - organizes points in
multidimensional space so the nearest point to a query can be found
in roughly O(log n) time on average, by recursively splitting space
with axis-aligned hyperplanes that alternate which coordinate axis
they split on at each tree depth.

## Decisions worth knowing

- **The splitting axis cycles through dimensions by depth, not
  always the same axis**: splitting only on one axis would leave
  points with the same coordinate on that axis badly undivided
  regardless of how different their other coordinates are -
  cycling the axis ensures every dimension gets a turn dividing the
  space.
- **Nearest-neighbor search still checks the "other side" of a
  splitting plane, not just the matching half**: the true nearest
  point can be just across the plane from the query. `_nearest`
  only skips the other side when the plane itself is already
  farther from the query than the best match found so far - that
  distance comparison is what makes pruning safe without missing a
  genuinely closer point.
- **Distances are compared as squared distances throughout, not
  actual Euclidean distances**: comparing which of two points is
  closer gives the same answer either way since squaring is
  monotonic on non-negative numbers, avoiding a square root on
  every comparison made during the search.

## Usage

```python
from kd_tree_nearest import KDTree

tree = KDTree(points)
tree.nearest(query_point)
tree.k_nearest(query_point, k=5)
```

## Tests

`pytest` (5 tests, including 30 random 2D trials and 20 random 3D
trials) plus an end-to-end demo: 5000 random 2D points with a
nearest-city-style query and a 5-nearest-neighbors lookup.

- `test_nearest_matches_brute_force_distance_over_many_random_2d_cases`
  and `test_k_nearest_matches_brute_force_over_many_random_3d_cases`
  are the strongest available correctness checks - the tree's
  results are compared against an independent, trivially-correct
  brute-force linear scan across many random point sets and
  queries, in both 2D and 3D.

## Known limitations

- The tree is built once from a fixed point set at construction;
  there's no incremental insertion or deletion after building.
- Performance degrades toward O(n) in high dimensions or with
  highly clustered points (the "curse of dimensionality"), a known
  limitation of k-d trees generally, not specific to this
  implementation.
