"""Whose prompt is read first: a request counts by the tokens it still has to read, waiting or under way."""
import threading
import unittest

from serve.tests import test_parallel


class ReadOrder(test_parallel.ParallelCase):
    control_order = test_parallel.ParallelService.control_order

    def test_a_cached_turn_counts_only_its_new_tokens(self):
        """A long turn whose conversation an idle slot holds goes before a long read that gave way; a new one does not."""
        self.start(2)
        e = self.engine
        key = (e.gen, 7)
        e.held_tokens = {key: None}
        e.wait_lens.append([121_000, 0, key, 121_000])
        try:
            e._note_left(e.gen, "LEFT 7 119000")
            left = e.wait_lens[0][0]
        finally:
            e.wait_lens.clear()
        self.assertEqual(left, 2_000)
        self.assertEqual(self.control_order([("read", 200_000, True), ("turn", left, False)]), ["turn", "read"])
        self.assertEqual(self.control_order([("read", 200_000, True), ("new", 121_000, False)]), ["read", "new"])


class ReadUnderWay(unittest.TestCase):
    engine = test_parallel.GiveWayCancel.engine

    def test_a_read_under_way_counts_what_it_has_left(self):
        """It gives way to a request under half of that, not of its whole prompt: a long turn that is nearly read, or that a
        slot covers but for its end, goes on."""
        e, asked, cancel = self.engine([True, False], 1, None), [], threading.Event()
        e._shorter_waiting = lambda plen, free=1: asked.append(plen)

        def control(cancel, on_token, idle=None, **kw):
            idle()
            e._note_read("PP 20 60 1 1".split())
            idle()
            e._note_read("PP 50 60 1 1".split())
            idle()
            cancel.set()
            e._ctl_result = ("cancel", False)
            if False:
                yield None
        e._control = control
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertEqual(asked, [60, 40])  # the nearly finished read cannot give way

    def test_a_read_that_gave_way_counts_what_its_slot_lacks(self):
        e, waits, cancel = self.engine([True, False], 1, (1, 40)), [], threading.Event()
        take = e._take_control

        def take_control(cancel, plen, after_epoch=None):
            waits.append((plen, after_epoch is not None))
            return (yield from take(cancel, plen, after_epoch))
        control = e._control

        def once(cancel, on_token, **kw):       # gives way, and the client leaves at the next one
            yield from control(threading.Event() if len(waits) < 2 else cancel, on_token, **kw)
        e._take_control, e._control = take_control, once
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertEqual(waits[:2], [(60, False), (20, True)])


if __name__ == "__main__":
    unittest.main()
