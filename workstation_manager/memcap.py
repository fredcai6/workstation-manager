"""Hold a process that is already running to a memory limit.

`enter` moves this process (and all it starts from then on) into its own systemd scope
with MemoryMax, so an overrun kills something in the scope, not on the rest of the box.
The kernel kills without a word, so a small watcher stays in the scope and, once the
process is gone, says on its stderr that the limit was the reason.

Run as a script, this file is that watcher: memcap.py PID SCOPE_CGROUP MESSAGE.
MESSAGE is for the scope's own limit; a kill from further up gets its own words.
Stdlib only and no package imports, so it starts in any venv.
"""

import os
import select
import subprocess
import sys
import time

MIB = 1024 * 1024
MANAGER = ("org.freedesktop.systemd1", "/org/freedesktop/systemd1", "org.freedesktop.systemd1.Manager")


def _cgroup() -> str:
    with open("/proc/self/cgroup") as f:
        return "/sys/fs/cgroup" + f.read().strip().split("::", 1)[1]


SHARED = ("\nws: the kernel killed this run or part of it because the memory the queue shares ran out, "
          "not at the run's own limit. Run it again.")


def _count(path: str, key: str) -> int:
    try:
        with open(path) as f:
            return next(int(l.split()[1]) for l in f if l.startswith(key + " "))
    except (OSError, StopIteration, ValueError):
        return 0


def enter(unit: str, mem_mib: int, message: str, slice_: str = "", timeout: float = 5.0) -> str:
    """Move this process into scope `unit` (in `slice_`, if given), limited to `mem_mib` with no swap; its cgroup.
    Raises if that cannot be done."""
    r = subprocess.run(
        ["busctl", "--user", "call", *MANAGER, "StartTransientUnit", "ssa(sv)a(sa(sv))",
         f"{unit}.scope", "fail", "6" if slice_ else "5",
         *(("Slice", "s", slice_) if slice_ else ()),
         "PIDs", "au", "1", str(os.getpid()),
         "MemoryMax", "t", str(mem_mib * MIB),
         "MemorySwapMax", "t", "0",
         "OOMPolicy", "s", "continue",
         "CollectMode", "s", "inactive-or-failed",
         "0"], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(r.stderr.strip() or "systemd refused the scope")
    deadline = time.monotonic() + timeout       # the move itself is a queued systemd job
    while not _cgroup().endswith(f"/{unit}.scope"):
        if time.monotonic() > deadline:
            raise RuntimeError("systemd did not move the process in time")
        time.sleep(0.01)
    cg = _cgroup()
    # Detached, so it is no child of ours (tests may count those) and Ctrl-C passes it by.
    subprocess.run(["setsid", "--fork", sys.executable, "-I", "-S", os.path.realpath(__file__),
                    str(os.getpid()), cg, message], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, timeout=timeout)
    return cg


def watch(pid: int, cgroup: str, message: str) -> None:
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        pass                                    # gone already
    else:
        select.select([fd], [], [])
    if _count(cgroup + "/memory.events", "oom_kill"):
        own = _count(cgroup + "/memory.events.local", "oom")
        print(message if own else SHARED, file=sys.stderr, flush=True)


if __name__ == "__main__":
    watch(int(sys.argv[1]), sys.argv[2], sys.argv[3])
