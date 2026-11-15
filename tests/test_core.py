import math
import unittest

from disjoint_sparse_table import DisjointSparseTable, build


class TestDisjointSparseTable(unittest.TestCase):
    def test_min_basic(self):
        data = [5, 2, 8, 1, 9, 3]
        st = DisjointSparseTable(data, min)
        self.assertEqual(st.query(0, 5), 1)
        self.assertEqual(st.query(0, 1), 2)
        self.assertEqual(st.query(1, 2), 2)
        self.assertEqual(st.query(3, 3), 1)
        self.assertEqual(st.query(4, 5), 3)

    def test_max_basic(self):
        data = [5, 2, 8, 1, 9, 3]
        st = build(data, max)
        self.assertEqual(st.query(0, 5), 9)
        self.assertEqual(st.query(0, 0), 5)
        self.assertEqual(st.query(2, 4), 9)
        self.assertEqual(st.query(5, 5), 3)

    def test_gcd(self):
        data = [12, 18, 24, 30, 36]
        st = DisjointSparseTable(data, math.gcd)
        self.assertEqual(st.query(0, 4), 6)
        self.assertEqual(st.query(1, 3), 6)
        self.assertEqual(st.query(2, 2), 24)
        self.assertEqual(st.query(0, 1), 6)
        self.assertEqual(st.query(3, 4), 6)

    def test_single_element(self):
        st = DisjointSparseTable([42], min)
        self.assertEqual(st.query(0, 0), 42)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            DisjointSparseTable([], min)

    def test_out_of_bounds(self):
        st = DisjointSparseTable([1, 2, 3], min)
        with self.assertRaises(IndexError):
            st.query(-1, 1)
        with self.assertRaises(IndexError):
            st.query(0, 3)

    def test_left_greater_than_right(self):
        st = DisjointSparseTable([1, 2, 3], min)
        with self.assertRaises(ValueError):
            st.query(2, 1)

    def test_full_range_odd_length(self):
        data = [7, 3, 9, 1, 5]
        st = DisjointSparseTable(data, min)
        self.assertEqual(st.query(0, 4), 1)

    def test_power_of_two_length(self):
        data = [4, 1, 6, 2, 8, 3, 7, 5]
        st = DisjointSparseTable(data, min)
        self.assertEqual(st.query(0, 7), 1)
        self.assertEqual(st.query(2, 5), 2)
        self.assertEqual(st.query(6, 7), 5)

    def test_build_alias(self):
        st = build([3, 1, 2], min)
        self.assertIsInstance(st, DisjointSparseTable)
        self.assertEqual(st.query(0, 2), 1)

    def test_operation_order_matters_for_noncommutative(self):
        # String concatenation is associative but not commutative and not
        # idempotent.  The table is only guaranteed for idempotent ops, but
        # we can still check that the chosen order is consistent for this
        # small case where idempotence is not required by the query shape.
        data = ["a", "b", "c"]
        st = DisjointSparseTable(data, lambda x, y: x + y)
        # Query [0, 1] uses the level where 0 and 1 differ: suffix at 0 is
        # "a", prefix at 1 is "b", combined as op("a", "b") = "ab".
        self.assertEqual(st.query(0, 1), "ab")
        # Query [1, 2] similarly gives "bc".
        self.assertEqual(st.query(1, 2), "bc")


if __name__ == "__main__":
    unittest.main()
