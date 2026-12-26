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

    def test_budget_and_legacy_engine(self):
        from unittest.mock import patch
        from serve import server
        for multi, budget, count in [(0, 12, 1), (1, 9, 2), (1, 12, 3)]:
            with self.subTest(multi=multi, budget=budget), patch.object(server, "COALESCE_TOKENS", budget):
                self.sent.clear()
                eng = self.engine
                eng.info = {"image_multi": multi}
                eng.slot_busy = [True, False, False, False]
                eng.slot_claims = {0}
                eng.slot_held = [[], [], [], []]
                eng.pick_slot = lambda _: next((i for i, v in enumerate(eng.slot_busy) if not v), None)
                eng.wait_lens = []
                for i in range(5):
                    event = threading.Event()
                    event._strata_pair_input = ([1, 2, 3], f"/tmp/{i}.sve")
                    eng.wait_lens.append([3, 0, True, None, event, False])
                eng.wait_lens[0][4].set()
                self.assertTrue(self.pair())
                self.assertEqual(len(self.sent), count)
                self.assertEqual(eng.slot_claims, set(range(count + 1)))
                self.assertNotIn("/tmp/0.sve", " ".join(self.sent))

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

    def test_three_slots(self):
        self.run_pair(3)

    def test_eight_slots(self):
        self.run_pair(8)

    def test_four_slots(self):
        self.run_pair(4)

    def run_pair(self, slots):
        import concurrent.futures
        import os
        from unittest.mock import patch
        from serve import test_parallel as suite, server

        case = suite.FakeEngineCase()
        self.addCleanup(case.tearDown)
        fake = suite.FAKE_BATCH.replace("INFO engine=", "INFO image_pair=1 image_multi=1 engine=")
        marker = '    if line.startswith(("GEN ", "BGEN ")):'
        fake = fake.replace(marker, '''    if line.startswith("BCOI "):
        print("BCOK " + line.split()[1] + " 59", flush=True)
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

            with patch.object(eng, "_send", wraps=eng._send) as spy, concurrent.futures.ThreadPoolExecutor(slots) as pool:
                replies = list(pool.map(send, range(slots)))
            commands = [c.args[0].split() for c in spy.call_args_list]
            prep = [c for c in commands if c[0] == "BCOI"]
            reads = [c for c in commands if c[0] == "BGENI"]
            self.assertEqual(len(prep), slots - 1)
            self.assertEqual(len(reads), slots)
            self.assertEqual(len({c[1] for c in reads}), slots)
            self.assertEqual(commands[:slots-1], prep)
            by_slot = {c[1]: c for c in reads[1:]}
            for _, slot, path in prep:
                self.assertIn(path, by_slot[slot])
                self.assertNotIn(path, reads[0])
            self.assertTrue(all(replies))
