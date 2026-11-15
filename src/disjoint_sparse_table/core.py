"""Disjoint Sparse Table.

Preprocesses an array so that idempotent range queries (min, max, gcd, ...)
can be answered in O(1) time.  The classic sparse table needs O(n log n)
memory and O(1) query time for idempotent operations; the disjoint sparse
table uses the same asymptotic memory but a smaller constant and answers
queries with a single lookup instead of two.

The table is built over the binary representation of the array.  For every
level k (0-indexed), the array is split into blocks of size 2**(k+1).  For
each block we compute prefix aggregates from the midpoint to the left and
suffix aggregates from the midpoint to the right.  A query [l, r] is
answered by finding the highest bit where l and r differ; the answer is the
combination of the suffix aggregate ending at l and the prefix aggregate
starting at r in the block defined by that bit.

Idempotence is required: combining a value with itself must yield the same
value.  min, max, gcd, bitwise and/or all satisfy this.  Sum does not.
"""

from __future__ import annotations

from typing import Callable, Generic, List, Sequence, TypeVar

T = TypeVar("T")


class DisjointSparseTable(Generic[T]):
    """A disjoint sparse table for O(1) idempotent range queries.

    Parameters
    ----------
    data:
        The sequence to preprocess.  It is copied, so later mutation of the
        input does not affect the table.
    op:
        A binary operation that is associative and idempotent.  It must be
        safe to call with any two elements from the input (or the result of
        previous calls).  Typical choices: ``min``, ``max``, ``math.gcd``.

    Raises
    ------
    ValueError
        If ``data`` is empty.
    """

    __slots__ = ("_op", "_n", "_log", "_table")

    def __init__(self, data: Sequence[T], op: Callable[[T, T], T]) -> None:
        n = len(data)
        if n == 0:
            raise ValueError("DisjointSparseTable requires a non-empty array")
        self._op = op
        self._n = n
        # Number of levels needed: ceil(log2(n)).  For n == 1 there are no
        # levels, and every query is a single element.
        log = 0
        while (1 << log) < n:
            log += 1
        self._log = log

        # table[k][i] is the aggregate for the block at level k that contains
        # index i, covering the half of the block on i's side of the midpoint.
        table: List[List[T]] = []
        for k in range(log):
            block = 1 << (k + 1)
            half = 1 << k
            row: List[T] = [None] * n  # type: ignore[list-item]
            for start in range(0, n, block):
                mid = start + half
                if mid >= n:
                    # The block is incomplete; the midpoint lies past the end.
                    # Only the left half exists, and it is already covered by
                    # a lower level, so nothing to do here.
                    continue
                # Left half: suffix aggregates from mid-1 down to start.
                acc = data[mid - 1]
                row[mid - 1] = acc
                for i in range(mid - 2, start - 1, -1):
                    acc = op(data[i], acc)
                    row[i] = acc
                # Right half: prefix aggregates from mid up to min(mid+half, n).
                end = min(mid + half, n)
                acc = data[mid]
                row[mid] = acc
                for i in range(mid + 1, end):
                    acc = op(acc, data[i])
                    row[i] = acc
            table.append(row)
        if log == 0:
            # n == 1: no levels, so store the lone element in a single row.
            table.append([data[0]])
        self._table = table

    def query(self, left: int, right: int) -> T:
        """Return the aggregate over the inclusive range ``[left, right]``.

        Both endpoints are inclusive.  ``left`` must be less than or equal to
        ``right``, and both must be valid indices into the original array.
        """
        if left > right:
            raise ValueError("left must be <= right")
        if left < 0 or right >= self._n:
            raise IndexError("query range out of bounds")
        if left == right:
            # Single element: the identity of the operation is not needed.
            # For n == 1 the element is stored in the single level-0 row;
            # otherwise level 0 covers every index.
            return self._table[0][left]
        # Find the highest bit where left and right differ.
        diff = left ^ right
        k = diff.bit_length() - 1
        return self._op(self._table[k][left], self._table[k][right])


def build(data: Sequence[T], op: Callable[[T, T], T]) -> DisjointSparseTable[T]:
    """Convenience constructor mirroring the class.

    Exists so callers can write ``build(data, op)`` without importing the
    class name, which is handy in generic code.
    """
    return DisjointSparseTable(data, op)
