"""The order of the queue: priority, then (waited + run) / run on learned run times."""
import dataclasses
import tempfile
import time
import unittest
from pathlib import Path

from .test_scheduler import job, run, view
from workstation_manager.board import queue_view
from workstation_manager.scheduler import project, queue_order
from workstation_manager.store import Store

NOW = 10_000.0


def timed(id, waited, expect, **kw):
    return dataclasses.replace(job(id, 0, submitted=NOW - waited, **kw), expect_seconds=expect)


def ids(items, learned=None):
    return [j.id for j in queue_order(items, NOW, learned)]


class TestOrder(unittest.TestCase):
    def test_short_run_passes_a_long_one_that_came_first(self):
        self.assertEqual(ids([timed(1, 600, 10_000), timed(2, 60, 120)]), [2, 1])

    def test_a_long_run_climbs_as_it_waits(self):
        # the long one has waited its own length (ratio 2); the short one has just come (ratio 1)
        self.assertEqual(ids([timed(1, 9_000, 9_000), timed(2, 0, 120)]), [1, 2])

    def test_priority_comes_before_everything(self):
        self.assertEqual(ids([timed(1, 0, 10_000, priority=1), timed(2, 5_000, 60)]), [1, 2])

    def test_equal_or_unknown_runs_go_first_come_first_served(self):
        self.assertEqual(ids([timed(2, 10, 600), timed(1, 20, 600)]), [1, 2])
        self.assertEqual(ids([timed(2, 10, None), timed(1, 20, None)]), [1, 2])

    def test_the_learned_typical_time_beats_the_guess(self):
        a, b = timed(1, 600, 600), timed(2, 600, 7_200)
        self.assertEqual(ids([a, b]), [1, 2])
        self.assertEqual(ids([a, b], {"job:2": (60, 7_200)}), [2, 1])

    def test_runs_of_a_few_seconds_count_as_a_minute(self):
        self.assertEqual(ids([timed(1, 20, 50), timed(2, 10, 1)]), [1, 2])

    def test_decide_and_projection_use_it(self):
        # Room on the card for one at a time.
        a = dataclasses.replace(timed(1, 600, 10_000), vram_mib=20_000)
        b = dataclasses.replace(timed(2, 60, 7_200), vram_mib=20_000)
        self.assertEqual(run(view(queued=[a, b], pair="down")), [("start_job", 1)])
        v = view(queued=[a, b], pair="down", learned={"job:2": (120, 300)})
        self.assertEqual(run(v), [("start_job", 2)])
        p = project(v, 1024)
        self.assertLess(p["job:2"][0], p["job:1"][0])

    def test_status_page_lists_the_same_order(self):
        with tempfile.TemporaryDirectory() as d:
            s = Store(Path(d) / "broker.db")
            now = time.time()
            ids_ = [s.submit(n, None, 0, ["x"], "/", 0, 60, now=now - w, expect_seconds=e)
                    for n, w, e in (("long", 600, 10_000), ("short", 60, 7_200))]
            self.assertEqual([q["id"] for q in queue_view(s)], ids_)
            s.set_kv("daemon", {"estimates": {f"job:{ids_[1]}": [120, 300]}})
            self.assertEqual([q["id"] for q in queue_view(s)], ids_[::-1])


if __name__ == "__main__":
    unittest.main()
