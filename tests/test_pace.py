"""How long a running job has left: its estimate blended with its chunk pace."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from workstation_manager.scheduler import expected_end, paced_seconds
from workstation_manager.store import Store


def marks(times, first=1, total=100):
    """A mark at each chunk from `first`, at the given times."""
    return [(t, first + i, total) for i, t in enumerate(times)]


def job(expect=None, started=0.0):
    return SimpleNamespace(started_at=started, expect_seconds=expect)


class TestPace(unittest.TestCase):
    def test_steady_chunks_meet_the_estimate_halfway_at_half_done(self):
        m = marks([10.0 * i for i in range(51)])            # chunks 1..51, 10 s each
        self.assertEqual(paced_seconds(m, 500.0), (1000.0, 0.5))
        end, over = expected_end(job(3000), 500.0, m)
        self.assertEqual((end, over), (0.5 * 3000 + 0.5 * 1000, False))

    def test_too_few_chunks_keep_the_estimate(self):
        self.assertIsNone(paced_seconds(marks([0.0, 10.0, 20.0]), 20.0))
        self.assertEqual(expected_end(job(3000), 20.0, marks([0.0, 10.0, 20.0])), (3000.0, False))

    def test_chunks_getting_longer_stretch_the_forecast(self):
        times, t = [], 0.0
        for i in range(51):
            times.append(t)
            t += 5.0 + 0.2 * i                               # each chunk slower than the last
        steady = paced_seconds(marks([times[-1] / 50 * i for i in range(51)]), times[-1])[0]
        slowing = paced_seconds(marks(times), times[-1])[0]
        self.assertGreater(slowing, steady * 1.2)

    def test_chunks_getting_quicker_are_taken_at_the_average(self):
        times, t = [], 0.0
        for i in range(51):
            times.append(t)
            t += 15.0 - 0.2 * i
        avg = times[-1] / 50
        self.assertAlmostEqual(paced_seconds(marks(times), times[-1])[0], times[-1] + 50 * avg)  # chunks 51..100 left

    def test_a_resumed_run_is_timed_on_the_chunks_it_ran(self):
        # Picked up at chunk 61 at t=100 (started at 0, spent 100 s loading), 10 s a chunk.
        m = marks([100.0 + 10.0 * i for i in range(21)], first=61)
        total, share = paced_seconds(m, 300.0)
        self.assertEqual(total, 400.0)                       # chunks 61..100
        self.assertEqual(share, 0.5)
        self.assertEqual(expected_end(job(None), 300.0, m), (500.0, False))

    def test_the_forecast_pulls_in_step_by_step(self):
        # Planned 3000 s, really 1000 s: the forecast falls toward 1000 as chunks pass.
        ends = [expected_end(job(3000), 10.0 * n, marks([10.0 * i for i in range(n + 1)]))[0]
                for n in range(5, 100, 10)]
        self.assertEqual(ends, sorted(ends, reverse=True))
        self.assertLess(ends[-1] - 1000, 0.1 * 2000)

    def test_past_the_blend_is_past_its_estimate(self):
        m = marks([0.0, 10.0, 20.0, 30.0], total=4)
        self.assertEqual(expected_end(job(10), 500.0, m)[1], True)


class TestMarks(unittest.TestCase):
    def test_a_mark_per_chunk_reached(self):
        with tempfile.TemporaryDirectory() as d:
            st = Store(Path(d) / "db")
            jid = st.submit("x", "me", 0, ["true"], "/", 0, 30)
            for at, c in ((1.0, 1), (2.0, 1), (3.0, 2), (4.0, 3)):
                st.progress(jid, chunk=c, chunks=10, now=at)
            st.progress(jid, pct=50.0, now=5.0)
            self.assertEqual(st.chunk_marks(jid, 0.0), [(1.0, 1, 10), (3.0, 2, 10), (4.0, 3, 10)])
            self.assertEqual(st.chunk_marks(jid, 2.5), [(3.0, 2, 10), (4.0, 3, 10)])


if __name__ == "__main__":
    unittest.main()
