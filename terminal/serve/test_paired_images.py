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


class ProtocolTest(unittest.TestCase):
    def test_two_admissions(self):
        self.run_pair(2)

    def test_four_slots(self):
        self.run_pair(4)

    def run_pair(self, slots):
        import concurrent.futures
        import os
        from unittest.mock import patch
        from serve import test_parallel as suite, server

        case = suite.FakeEngineCase()
        self.addCleanup(case.tearDown)
        fake = suite.FAKE_BATCH.replace("INFO engine=", "INFO image_pair=1 engine=")
        marker = '    if line.startswith(("GEN ", "BGEN ")):'
        fake = fake.replace(marker, '''    if line.startswith("BCOI "):
        print("BCOK 1 2", flush=True)
        continue
    line = line.replace("BGENI ", "BGEN ").replace("GENI ", "GEN ")
''' + marker)
        with patch.object(suite, "FAKE_BATCH", fake), patch.object(server, "COALESCE_WAIT_MS", 500), \
                patch.dict(os.environ, STRATA_PAIR_IMAGES="1"):
            case.start(slots, slot_cache=True)
            eng = case.engine

            def send(k):
                return list(eng.generate_batched([44, 43, 45] * 20, 12, {}, threading.Event(),
                                                 embeddings=f"/tmp/test{k}.sve"))

            with patch.object(eng, "_send", wraps=eng._send) as spy, concurrent.futures.ThreadPoolExecutor(2) as pool:
                replies = list(pool.map(send, range(2)))
            commands = [c.args[0].split() for c in spy.call_args_list]
            self.assertEqual([c[0] for c in commands[:3]], ["BCOI", "BGENI", "BGENI"])
            self.assertEqual(commands[0][1], commands[2][1])
            self.assertIn(commands[0][2], commands[2])
            self.assertNotIn(commands[0][2], commands[1])
            self.assertTrue(all(replies))
