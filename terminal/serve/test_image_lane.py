import threading
import time
import unittest
from serve.server import ImageLane, QueueWaitExpired, ClientGone


class LaneTest(unittest.TestCase):
    def test_timeout_cancel_and_owner(self):
        lane = ImageLane()
        a, b = threading.Event(), threading.Event()
        lane.enter(a, None)
        lane.enter(a, None)
        lane.leave(b)
        with self.assertRaises(QueueWaitExpired):
            lane.enter(b, 0)
        b.set()
        with self.assertRaises(ClientGone):
            lane.enter(b, None)
        self.assertEqual(lane.status(), dict(active=1, queued=0, admitted=1))
        lane.leave(a)
        self.assertEqual(lane.status()["active"], 0)

    def test_fifo_with_disconnect(self):
        lane = ImageLane()
        seen, threads = [], []
        events = [threading.Event() for _ in range(5)]
        lane.enter(events[0], None)

        def run(i):
            try:
                lane.enter(events[i], 4)
                seen.append(i)
                lane.leave(events[i])
            except ClientGone:
                return

        for i in range(1, 5):
            t = threading.Thread(target=run, args=(i,))
            t.start()
            threads.append(t)
            end = time.monotonic() + 2
            while lane.status()["queued"] < i and time.monotonic() < end:
                time.sleep(.01)
            self.assertEqual(lane.status()["queued"], i)
        events[2].set()
        lane.leave(events[0])
        for t in threads:
            t.join(5)
        self.assertEqual(seen, [1, 3, 4])
        self.assertEqual(lane.status(), dict(active=0, queued=0, admitted=4))


    def test_only_zero_can_read_images(self):
        from serve.server import lane_slot
        for busy, image, text in [([False, False], 0, 1), ([True, False], None, 1),
                                  ([False, True], 0, 0), ([True, True], None, None)]:
            self.assertEqual(lane_slot(busy, True), image)
            self.assertEqual(lane_slot(busy, False), text)

