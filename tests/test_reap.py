"""A stop kills the job's process group after the grace period even when the leader exits first."""
import os
import signal
import subprocess
import sys
import time

from workstation_manager import runner

# the leader starts a child that ignores SIGTERM and holds the output pipe, then exits at SIGTERM (as make does)
SCRIPT = r"""
import os, signal, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('child', flush=True); time.sleep(600)"])
print(child.pid, flush=True)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(2))
time.sleep(600)
"""


def test_group_killed_after_leader_exits(monkeypatch):
    killed = []
    monkeypatch.setattr(runner, "kill_labelled_containers", lambda lab: killed.append(lab))
    proc = subprocess.Popen([sys.executable, "-c", SCRIPT], stdout=subprocess.PIPE, start_new_session=True)
    child_pid = int(proc.stdout.readline())
    assert proc.stdout.readline().strip() == b"child"   # its SIGTERM handler is set
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=10)                       # the leader is gone, the child is not
    time.sleep(0.3)
    os.kill(child_pid, 0)
    t0 = time.time()
    runner.reap_after_grace(proc, 1, "workstation-manager.job=0")
    assert time.time() - t0 < 5
    for _ in range(50):                         # the child is SIGKILLed (reaped by init once orphaned)
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        with open(f"/proc/{child_pid}/stat") as f:
            if f.read().split()[2] == "Z":
                break
        time.sleep(0.1)
    else:
        raise AssertionError("child survived the reap")
    assert proc.stdout.read() is not None       # the pipe closes, so the wrapper's read loop ends
    assert killed == ["workstation-manager.job=0"]
