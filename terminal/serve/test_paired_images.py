import threading
import unittest
from types import SimpleNamespace
from serve.server import StrataEngine


class PairTest(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.lead, self.other = threading.Event(), threading.Event()
        self.other._strata_pair_input = ([1, 2, 3], "/tmp/follower.sve")
        self.engine = SimpleNamespace(
            slot_cv=threading.Condition(), slot_busy=[True, False],
            slot_claims={0}, slot_held=[[1], [9]], _send=self.sent.append,
            pick_slot=lambda ids: 1,
            wait_lens=[[3, 0, True, None, self.other, False]])

    def pair(self):
        return StrataEngine._pair_image(self.engine, self.lead, [1, 2, 3])

    def test_pair_once(self):
        self.assertTrue(self.pair())
        self.assertFalse(self.pair())
        self.assertEqual(self.sent, ["BCOI 1 /tmp/follower.sve"])
        self.assertEqual(self.other._strata_preslot, 1)
        self.assertEqual(self.engine.slot_claims, {0, 1})
        self.assertEqual(self.engine.slot_held[1], [])

    def test_mismatch(self):
        self.other._strata_pair_input = ([1, 4, 3], "/tmp/other.sve")
        self.assertFalse(self.pair())
        del self.other._strata_pair_input
        self.assertFalse(self.pair())
        self.assertEqual(self.sent, [])

    def test_cancel_or_no_room(self):
        self.engine.pick_slot = lambda _: None
        self.assertFalse(self.pair())
        self.engine.pick_slot = lambda _: 1
        self.other.set()
        self.assertFalse(self.pair())
        self.assertEqual(self.engine.slot_claims, {0})
