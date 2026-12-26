"""End to end on this machine: real systemd units, real pinning, a real pytest run
through the hook. The broker is a private one (its own state dir, no proxy); the
card and the interactive pair are stubbed. Skipped without a systemd user manager."""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from workstation_manager import config, daemon
from workstation_manager.config import REPO


def have_systemd() -> bool:
    return shutil.which("systemd-run") is not None and subprocess.run(
        ["systemctl", "--user", "is-system-running"], capture_output=True).returncode in (0, 1)


@unittest.skipUnless(have_systemd(), "needs a systemd user manager")
class TestLive(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.conf = d / "config.toml"
        self.slice = f"wstest{os.getpid()}.slice"     # never the live queue's
        self.conf.write_text(f'state_dir = "{d / "state"}"\npage_dirs = []\nmem_margin_mib = 1024\n'
                             f'queue_slice = "{self.slice}"\n')
        self.env = dict(os.environ, WORKSTATION_MANAGER_CONFIG=str(self.conf), WS_EXPECT="1m")
        # The pytest lease this suite runs under sets the thread counts for its own core.
        for k in ("WS_JOB_ID", "WS_LEASE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "MKL_NUM_THREADS"):
            self.env.pop(k, None)
        self.cfg = config.load(self.conf)
        self.patches = [mock.patch.dict(os.environ, WORKSTATION_MANAGER_CONFIG=str(self.conf)),
                        mock.patch.object(daemon.interactive, "state", return_value="up"),
                        mock.patch.object(daemon.interactive, "loaded_model", return_value="default"),
                        mock.patch.object(daemon, "read_card", return_value=("card", 32624, 12000, 0))]
        for p in self.patches:
            p.start()
        self.d = daemon.Daemon(self.cfg)
        # The machine's real load is not this test's business: every core reads idle.
        self.d.meter.sample = lambda now=None: [0.0] * len(self.d.cores)
        self.stop = threading.Event()
        self.ticker = threading.Thread(target=self.tick_loop, daemon=True)
        self.ticker.start()

    def tick_loop(self):
        while not self.stop.is_set():
            self.d.tick()
            time.sleep(0.3)

    def tearDown(self):
        self.stop.set()
        self.ticker.join()
        for p in self.patches:
            p.stop()
        for j in self.d.store.jobs():
            subprocess.run(["systemctl", "--user", "stop", j.unit], capture_output=True)
        subprocess.run(["systemctl", "--user", "stop", self.slice], capture_output=True)
        subprocess.run(["systemctl", "--user", "revert", self.slice], capture_output=True)
        self.tmp.cleanup()

    def ws(self, *args, **kw):
        return subprocess.run([sys.executable, str(REPO / "ws"), *args], env=self.env,
                              capture_output=True, text=True, cwd=self.tmp.name, **kw)

    def wait_job(self, jid, timeout=60):
        deadline = time.time() + timeout
        while time.time() < deadline:
            j = self.d.store.get(jid)
            if j.status in ("done", "failed"):
                return j
            time.sleep(0.3)
        self.fail(f"job {jid} still {self.d.store.get(jid).status}")

    def test_job_runs_pinned_to_its_cores(self):
        r = self.ws("submit", "--cores", "2", "--mem", "256M", "--name", "pin", "--",
                    sys.executable, "-c",
                    "import os; print('cpus', sorted(os.sched_getaffinity(0)), os.environ['OMP_NUM_THREADS'])")
        self.assertEqual(r.returncode, 0, r.stderr)
        j = self.wait_job(1)
        self.assertEqual(j.status, "done")
        log = (self.cfg.job_dir(1) / "log").read_text()
        self.assertIn(f"cpus {sorted(j.cpus)} 2", log)
        self.assertEqual(len(j.cpus), 4)  # two physical cores, both siblings each

    def test_job_past_its_memory_is_killed_and_not_retried(self):
        r = self.ws("submit", "--mem", "200M", "--name", "hog", "--",
                    sys.executable, "-c", "x = bytearray(600 * 1024 * 1024); x[::4096] = b'1' * len(x[::4096])")
        self.assertEqual(r.returncode, 0, r.stderr)
        j = self.wait_job(1)
        self.assertEqual((j.status, j.failures), ("failed", 1))
        events = [e["what"] for e in self.d.store.events(0)]
        self.assertTrue(any("memory limit" in e for e in events), events)

    def test_pytest_run_waits_for_and_holds_a_lease(self):
        t = Path(self.tmp.name) / "test_probe.py"
        t.write_text("import os\n"
                     "def test_pinned():\n"
                     "    assert os.environ.get('WS_LEASE')\n"
                     "    assert len(os.sched_getaffinity(0)) == 2, os.sched_getaffinity(0)\n")
        env = dict(self.env, PYTHONPATH=str(REPO / "pytest_hook"), PYTEST_PLUGINS="ws_pytest")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(t)],
                           env=env, capture_output=True, text=True, cwd=self.tmp.name, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        leases = self.d.store.leases(("done",))
        self.assertEqual(len(leases), 1)
        self.assertEqual(leases[0].kind, "pytest")
        self.assertIsNotNone(leases[0].granted_at)

    def limit(self, mib):
        """Pin the shared limit, whatever the rest of the box is doing."""
        from workstation_manager import cpu
        self.d.limit_queue = lambda *a: (0, None)
        time.sleep(1)                           # a tick already under way may still set its own
        cpu.set_slice_memory(self.slice, mib)

    GROW = "x = bytearray({0} * 1024 * 1024); x[::4096] = b'1' * len(x[::4096])"

    def test_the_broker_limits_the_slice_and_records_memory(self):
        r = self.ws("submit", "--mem", "400M", "--name", "steady", "--", sys.executable, "-c",
                    self.GROW.format(200) + "; import time; time.sleep(4)")
        self.assertEqual(r.returncode, 0, r.stderr)
        time.sleep(2.5)
        shown = subprocess.run(["systemctl", "--user", "show", self.slice, "-p", "MemoryMax", "--value"],
                               capture_output=True, text=True).stdout.strip()
        self.assertEqual(int(shown) // (1024 * 1024), self.d.queue_cap)
        self.assertLessEqual(self.d.queue_cap, self.d.store.get_kv("daemon")["mem"]["total_mib"] - 11264)
        self.assertGreater(self.d.mem_held["job:1"], 190)
        self.d.sample_at = 0
        time.sleep(0.8)
        held = [r[0] for r in self.d.store.db.execute("SELECT held_mib FROM mem_use WHERE key='job:1'")]
        self.assertGreater(max(held), 190)
        self.wait_job(1)

    def test_a_job_killed_at_the_shared_limit_is_requeued_not_failed(self):
        self.limit(300)
        flag = Path(self.tmp.name) / "second"
        # Over the shared limit the first time (within its own), small when it is run again.
        r = self.ws("submit", "--mem", "2G", "--retries", "0", "--name", "victim", "--", sys.executable, "-c",
                    f"import os; again = os.path.exists({str(flag)!r}); open({str(flag)!r}, 'w').close(); "
                    f"n = 10 if again else 600; x = bytearray(n * 1024 * 1024); x[::4096] = b'1' * len(x[::4096])")
        self.assertEqual(r.returncode, 0, r.stderr)
        j = self.wait_job(1)
        self.assertEqual((j.status, j.failures, j.interruptions), ("done", 0, 1))
        self.assertTrue(any("shared memory ran out" in e["what"] for e in self.d.store.events(0)))

    def test_pytest_killed_at_the_shared_limit_says_so(self):
        self.limit(300)
        r = self.pytest_probe(self.HOG)
        self.assertEqual(r.returncode, -9, r.stdout + r.stderr)
        self.assertIn("not at the run's own limit", r.stderr)

    def pytest_probe(self, body, *args, **env):
        (Path(self.tmp.name) / "test_probe.py").write_text(body)
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args, "test_probe.py"],
            env=dict(self.env, PYTHONPATH=str(REPO / "pytest_hook"), PYTEST_PLUGINS="ws_pytest", **env),
            capture_output=True, text=True, cwd=self.tmp.name, timeout=60)

    HOG = ("def test_hog():\n"
           "    x = bytearray(600 * 1024 * 1024); x[::4096] = b'1' * len(x[::4096])\n")

    def test_pytest_past_its_limit_is_killed_alone_and_says_why(self):
        self.conf.write_text(self.conf.read_text() + "pytest_mem_max_mib = 300\nlease_mem_mib = 100\n")
        r = self.pytest_probe(self.HOG)
        self.assertEqual(r.returncode, -9, r.stdout + r.stderr)
        self.assertIn("hit its 0.3 GB memory limit", r.stderr)
        self.assertIn("Make the test smaller", r.stderr)
        self.assertIn("ws run --mem", r.stderr)
        deadline = time.time() + 10             # the broker sees the process gone
        while self.d.store.leases(("granted",)) and time.time() < deadline:
            time.sleep(0.2)
        self.assertEqual(self.d.store.leases(("granted",)), [])

    def test_pytest_may_pass_its_declaration_and_is_counted_at_what_it_uses(self):
        self.conf.write_text(self.conf.read_text() + "lease_mem_mib = 100\n")
        seen = []
        real = daemon.scheduler.decide
        with mock.patch.object(daemon.scheduler, "decide",
                               side_effect=lambda v, *a, **k: (seen.extend(
                                   l.mem_mib for l in v.leases if l.status == "granted"), real(v, *a, **k))[1]):
            r = self.pytest_probe(self.HOG + "    import time; time.sleep(3)\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("memory limit", r.stderr)
        self.assertGreater(max(seen), 600)

    def test_ws_pytest_mem_raises_the_limit(self):
        self.conf.write_text(self.conf.read_text() + "pytest_mem_max_mib = 300\nlease_mem_mib = 100\n")
        r = self.pytest_probe(self.HOG, WS_PYTEST_MEM="1G")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_pytest_without_a_lease_is_still_limited(self):
        self.conf.write_text(self.conf.read_text() + "pytest_mem_max_mib = 300\nlease_mem_mib = 100\n"
                                                     "lease_wait_seconds = 0\nreserve_cores = 1\n")
        with mock.patch.object(daemon.scheduler, "decide", return_value=[]):    # nothing is granted
            r = self.pytest_probe(self.HOG)
        self.assertIn("running without a core lease", r.stderr)
        self.assertEqual(r.returncode, -9, r.stdout + r.stderr)

    @unittest.skipUnless(shutil.which("docker") and subprocess.run(
        ["docker", "image", "inspect", "alpine:latest"], capture_output=True).returncode == 0,
        "needs docker and alpine:latest")
    def test_container_killed_at_its_memory_cap_is_not_retried(self):
        sh = Path(self.tmp.name) / "hog.sh"
        sh.write_text('#!/bin/sh\nexec docker run --rm --label "$WS_JOB_LABEL" --cpuset-cpus "$WS_JOB_CPUS" '
                      '--memory "${WS_JOB_MEM_MIB}m" --memory-swap "${WS_JOB_MEM_MIB}m" '
                      'alpine:latest sh -c "sleep 8; tail /dev/zero"\n')
        sh.chmod(0o755)
        r = self.ws("submit", "--mem", "100M", "--name", "chog", "--", str(sh))
        self.assertEqual(r.returncode, 0, r.stderr)
        j = self.wait_job(1, timeout=90)
        self.assertEqual((j.status, j.failures), ("failed", 1))
        events = [e["what"] for e in self.d.store.events(0)]
        self.assertTrue(any("memory limit" in e for e in events), events)

    def test_ws_run_holds_a_lease_and_caps_memory(self):
        r = self.ws("run", "--cores", "1", "--mem", "200M", "--", sys.executable, "-c",
                    "import os; print(len(os.sched_getaffinity(0)), os.environ['WS_LEASE'])", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split()[0], "2")
        r = self.ws("run", "--mem", "200M", "--", sys.executable, "-c",
                    "x = bytearray(600 * 1024 * 1024); x[::4096] = b'1' * len(x[::4096])", timeout=60)
        self.assertEqual(r.returncode, 137, r.stderr)
        self.assertIn("raise --mem", r.stderr)


if __name__ == "__main__":
    unittest.main()
