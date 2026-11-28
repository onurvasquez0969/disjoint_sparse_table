# disjoint_sparse_table

Preprocesses an array so that idempotent range queries (min, max, gcd, ...) are answered in O(1) time using a disjoint sparse table.

```python
from disjoint_sparse_table import DisjointSparseTable

st = DisjointSparseTable([5, 2, 8, 1, 9, 3], min)
assert st.query(0, 5) == 1   # minimum over the whole array
assert st.query(2, 4) == 1   # minimum over indices 2..4 inclusive
```

The same table works for any associative, idempotent binary operation:

```python
import math
from disjoint_sparse_table import build

st = build([12, 18, 24, 30, 36], math.gcd)
assert st.query(0, 4) == 6
```

## Why this exists

A classic sparse table stores O(n log n) aggregates and answers a range query by combining two overlapping intervals.  For idempotent operations that is correct, but the two lookups are at different levels and the table is dense: every level covers every index.  The disjoint sparse table also uses O(n log n) memory, but each level covers the array with non-overlapping blocks, so only about half the entries are populated.  More importantly, a query resolves to exactly one level — the highest bit where the endpoints differ — and combines a suffix from the left endpoint with a prefix from the right endpoint.  That makes the query a single branch and two array reads, which is measurably faster in tight loops.

The trade-off is that the operation must be idempotent.  Sum is the common counterexample: `a + a != a`, so the overlapping-interval trick and the disjoint construction both fail.  For sum you want a Fenwick tree or a segment tree instead.

## Edge case you will hit

The table rejects empty input with `ValueError`.  A range query is inclusive on both ends: `query(l, r)` covers indices `l` through `r`.  Passing `l > r` raises `ValueError`, and passing an index outside `[0, n)` raises `IndexError`.  A single-element query `query(i, i)` is valid and returns the element itself.

## API

- `DisjointSparseTable(data, op)` — build a table from a non-empty sequence and an associative, idempotent binary operation.  Raises `ValueError` if `data` is empty.
- `DisjointSparseTable.query(left, right)` — return `op(data[left], ..., data[right])`.  Both endpoints are inclusive.
- `build(data, op)` — convenience function that returns a `DisjointSparseTable`; identical to calling the class directly.

## Design notes

The window stores values eagerly rather than keeping running aggregates. Running
sums drift with floating point over long streams, and recomputing from a small
buffer is cheap enough that the drift is not worth the speed.

