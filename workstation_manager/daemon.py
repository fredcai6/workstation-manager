"""The broker loop: observe the card, the cores and memory, ask the scheduler, apply its actions."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import socket
import threading
import time
from typing import Optional

from . import board, cpu, estimates, interactive, page, proxy, runner, scheduler
from .collector import collect
from .config import Config
from .store import ACTIVE, Store

log = logging.getLogger("workstation-manager")
# A unit that ends this soon after starting, unasked and with no exit record, never ran.
QUICK_EXIT_SECONDS = 30
SAMPLE_SECONDS = 60
ESTIMATE_SECONDS = 600           # how often run times are re-learned from the record
MEM_USE_KEEP_DAYS = 60
QUEUE_CAP_STEP_MIB = 256        # the shared limit is reset when it moves by this much
QUEUE_CAP_ROOM_MIB = 512        # and never set closer than this to what is held
SAMPLE_KEEP_DAYS = 180


def pick_card(devices, pci_id):
    """The configured card, or the AMD card with the most VRAM."""
    if pci_id:
        return next((d for d in devices if d.pci_id == pci_id), None)
    return max(devices, key=lambda d: d.vram_total_bytes or 0, default=None)


def read_card(cfg: Config):
    """(label, total MiB, used MiB, busy %) for the compute card; None where unreadable."""
    d = pick_card(collect(budget_seconds=2.0).devices, cfg.pci_id)
    if d is None:
        return None, None, None, None
    mib = lambda b: None if b is None else b // (1024 * 1024)
    return d.label, mib(d.vram_total_bytes), mib(d.vram_used_bytes), d.gpu_busy_percent


def cpu_cores(job) -> int:
    return 0 if job.legacy else job.cores


def usage_text(usage: dict, cores: int, mem_mib: int) -> str:
    """e.g. "used 1.6 of 2 cores, peak 10.2 of 16.0 GB, over 2.1h"; "" when nothing was measured."""
    wall, cpu_s, peak = usage.get("wall_seconds"), usage.get("cpu_seconds"), usage.get("peak_mib")
    bits = []
    if cpu_s is not None and wall:
        bits.append(f"{cpu_s / wall:.1f}" + (f" of {cores} cores" if cores else " cores"))
    if peak is not None:
        bits.append(f"peak {peak / 1024:.1f}" + (f" of {mem_mib / 1024:.1f} GB" if mem_mib else " GB"))
    if not bits:
        return ""
    return "used " + ", ".join(bits) + (f" over {wall / 3600:.1f}h" if wall and wall >= 360
                                        else f" over {wall:.0f}s" if wall else "")


class Daemon:
    def __init__(self, cfg: Config, store: Optional[Store] = None, gate: Optional[proxy.Gate] = None):
        self.cfg = cfg
        self.store = store or Store(cfg.db_path)
        self.gate = gate or proxy.Gate(cfg.queue_wait_seconds)
        self.pair = "down"
        self.pair_action: Optional[threading.Thread] = None
        # On-demand services: state, the thread starting/stopping one, when it came up.
        self.svc_state = {name: "down" for name in cfg.services}
        self.svc_action: dict = {}
        self.svc_up_at: dict = {}
        self.page_at = 0.0
        self.cores = cpu.topology()
        self.meter = cpu.Meter(self.cores)
        self.wake = threading.Event()
        self.cgroups: dict = {}  # unit -> cgroup path
        self.lease_usage: dict = {}  # lease id -> {"peak_mib", "cpu_seconds"} seen so far
        self.sample_at = 0.0
        self.model: Optional[estimates.Model] = None
        self.model_at = 0.0
        self.learned: dict = {}         # key -> (typical, plan) seconds, this tick
        self.mem_model: Optional[estimates.MemModel] = None
        # Memory pressure is read where systemd-oomd reads it (the whole box outside a user manager).
        self.pressure_cgroup = cpu.user_manager_cgroup()
        self.mem_used: dict = {}        # key -> MiB a running holder uses now
        self.mem_held: dict = {}        # ... of which not file cache
        self.queue_cap: Optional[int] = None    # the shared limit as last set (MiB)
        self.charged: dict = {}         # key -> MiB the scheduler counts for it, this tick
        self.seen_leases: dict = {}     # id -> granted lease, to record it once it ends
        # The hold runs from the owner's last assistant request, across restarts.
        self.gate.last_interactive_at = self.store.get_kv("last_interactive_at", 0.0)

    # -- reconcile --------------------------------------------------------
    def reconcile_jobs(self) -> None:
        for job in self.store.jobs(ACTIVE):
            if runner.is_active(job):
                continue
            res = runner.take_result(self.cfg, job.id)
            now = time.time()
            if res is None and job.stop_request is None and job.started_at \
                    and now - job.started_at < QUICK_EXIT_SECONDS:
                # Gone within seconds of starting, unasked, with no exit record: the unit
                # could not run the wrapper at all (its directory is gone, say). Count it
                # as a failure, so it is retried a few times, not requeued for ever.
                failed = job.failures >= job.retries
                self.store.update(job.id, status="failed" if failed else "queued",
                                  failures=job.failures + 1, stop_request=None,
                                  **({"ended_at": now} if failed else {}))
                self.store.event(job.id, f"ended {now - job.started_at:.0f}s after starting with no exit "
                                         f"record ({runner.unit_result(job)}); "
                                 + ("failed" if failed else f"retry {job.failures + 1}/{job.retries}"))
            elif res is None:
                # Unit gone with no recorded exit: power loss, OOM-killed wrapper, reboot.
                self.store.update(job.id, status="queued", interruptions=job.interruptions + 1,
                                  stop_request=None)
                self.store.event(job.id, "interrupted without an exit record; requeued")
            elif job.stop_request == "cancel":
                self.store.update(job.id, status="cancelled", ended_at=now,
                                  exit_code=res["exit_code"], stop_request=None)
                self.store.event(job.id, "cancelled")
            elif job.stop_request == "requeue":
                self.store.update(job.id, status="queued", interruptions=job.interruptions + 1,
                                  exit_code=res["exit_code"], stop_request=None)
                self.store.event(job.id, "stopped to make room; requeued")
            elif res["exit_code"] == 0:
                self.store.update(job.id, status="done", ended_at=now, exit_code=0)
                self.store.event(job.id, "done")
            elif res.get("box_oom"):
                self.store.update(job.id, status="queued", interruptions=job.interruptions + 1,
                                  exit_code=res["exit_code"])
                self.store.event(job.id, "killed because shared memory ran out, within its own limit; requeued")
            elif res.get("mem_oom"):
                self.store.update(job.id, status="failed", ended_at=now,
                                  failures=job.failures + 1, exit_code=res["exit_code"])
                self.store.event(job.id, f"killed at its memory limit ({job.mem_mib} MiB declared); "
                                         "not retried (resubmit with more --mem)")
            elif res.get("oom"):
                self.store.update(job.id, status="failed", ended_at=now,
                                  failures=job.failures + 1, exit_code=res["exit_code"])
                self.store.event(job.id, f"out of GPU memory at {job.vram_mib} MiB declared; "
                                         "not retried (resubmit with more --vram)")
            elif job.failures < job.retries:
                self.store.update(job.id, status="queued", failures=job.failures + 1,
                                  exit_code=res["exit_code"])
                self.store.event(job.id, f"exit {res['exit_code']}; retry {job.failures + 1}/{job.retries}")
            else:
                self.store.update(job.id, status="failed", ended_at=now,
                                  failures=job.failures + 1, exit_code=res["exit_code"])
                self.store.event(job.id, f"exit {res['exit_code']}; failed")
            self._record_attempt(job, res, now)
        for job in self.store.jobs(("queued",)):
            if job.stop_request == "cancel":
                self.store.update(job.id, status="cancelled", ended_at=time.time(), stop_request=None)
                self.store.event(job.id, "cancelled while queued")

    def _record_attempt(self, before, res, now) -> None:
        """One row per attempt, and a line saying what it used against what it declared."""
        after = self.store.get(before.id)
        if after.status in ("done", "failed", "cancelled"):
            outcome = after.status
        elif after.interruptions > before.interruptions:
            outcome = "requeued" if before.stop_request == "requeue" else "interrupted"
        else:
            outcome = "retry"
        usage = (res or {}).get("usage") or {}
        self.store.attempt("job", before.id, outcome, now, usage, name=before.name,
                           started_at=before.started_at,
                           exit_code=None if res is None else res.get("exit_code"),
                           cores=cpu_cores(before), mem_mib=before.mem_mib, vram_mib=before.vram_mib,
                           priority=before.priority, expect_seconds=before.expect_seconds)
        text = usage_text(usage, cpu_cores(before), before.mem_mib)
        if text:
            self.store.event(before.id, text)

    def reconcile_leases(self) -> None:
        current = self.store.leases()
        for lease in current:
            if not cpu.alive(lease.pid, lease.pid_start):
                self.store.end_lease(lease.id)
                self._record_lease(lease)
        # A lease its command ended itself (the usual way a `ws run` or pytest finishes)
        # is gone from the list: record it too, with what it used.
        live = {l.id for l in current}
        for lid, lease in list(self.seen_leases.items()):
            if lid not in live:
                self._record_lease(lease, ended=(self.store.lease(lid) or lease).ended_at)
        self.seen_leases = {l.id: l for l in current if l.status == "granted"
                            and cpu.alive(l.pid, l.pid_start)}
        self.store.prune_leases(time.time() - 86400)

    def _cgroup(self, unit: str):
        if unit not in self.cgroups:
            path = cpu.unit_cgroup(unit)
            if path is None or not path.exists():
                return None
            self.cgroups[unit] = path
        return self.cgroups[unit]

    def host_view(self, active, leases):
        """The cores and memory as the scheduler sees them, and memory that holders have
        declared but not yet used (it is about to leave MemAvailable)."""
        busy = self.meter.sample()
        total, available = cpu.meminfo()
        unrealized = 0
        self.mem_used, self.mem_held = {}, {}
        in_containers = 0
        for j in active:
            if j.mem_mib:
                boxed = cpu.container_memory_mib(runner.label(j))
                in_containers += boxed
                used = (cpu.memory_current_mib(self._cgroup(j.unit)) or 0) + boxed
                self.mem_held[j.key] = (cpu.held_mib(self._cgroup(j.unit)) or 0) + boxed
                unrealized += max(0, j.mem_mib - used)
                self.mem_used[j.key] = used
        for l in leases:
            if l.status != "granted":
                continue
            cg = self._cgroup(l.unit) if l.unit else None
            used = cpu.memory_current_mib(cg) if cg else None
            if used is None:
                used = cpu.rss_mib(l.pid)
            unrealized += max(0, l.mem_mib - used)
            self.mem_used[l.key] = used or 0
            held = cpu.held_mib(cg) if cg else None
            self.mem_held[l.key] = used or 0 if held is None else held
            # What it has used, kept while it runs: its scope is gone once it ends.
            cpu_s, peak = cpu.cgroup_usage(cg) if cg else (None, None)
            u = self.lease_usage.setdefault(l.id, {})
            u["peak_mib"] = max(u.get("peak_mib") or 0, peak or used)
            if cpu_s is not None:
                u["cpu_seconds"] = round(cpu_s, 1)
        live = {j.unit for j in active} | {l.unit for l in leases if l.unit} | {self.cfg.queue_slice}
        self.cgroups = {u: p for u, p in self.cgroups.items() if u in live}
        return (scheduler.CpuView([c.cpus for c in self.cores], list(busy), self.cfg.reserve_cores,
                                   self.cfg.lease_reserve_cores,
                                   self.cfg.small_lane_cores, self.cfg.small_job_seconds),
                scheduler.MemView(total, available, self.cfg.mem_margin_mib, unrealized,
                                  *cpu.memory_pressure(self.pressure_cgroup),
                                  self.cfg.mem_pressure_hold_pct, self.cfg.mem_pressure_stop_pct,
                                  *self.limit_queue(total, available, in_containers)))

    def limit_queue(self, total: int, available: int, in_containers: int):
        """Set the shared memory limit on queue work to what the rest of the box leaves it:
        (MiB it holds, MiB left to it; None without a limit). Jobs' containers run under
        Docker, outside the slice, so what they hold comes off the limit."""
        name = self.cfg.queue_slice
        if not name:
            return 0, None
        held = cpu.held_mib(self._cgroup(name)) or 0
        outside = max(0, total - available - held - in_containers)
        left = total - in_containers - max(self.cfg.queue_outside_mib, outside + self.cfg.queue_guard_mib)
        # A limit set below what is held would kill at once: the scheduler requeues a job
        # instead, and the limit follows it down.
        cap = max(left, held + QUEUE_CAP_ROOM_MIB)
        if self.queue_cap is None or abs(cap - self.queue_cap) >= QUEUE_CAP_STEP_MIB:
            try:
                cpu.set_slice_memory(name, cap)
                self.queue_cap = cap
            except Exception:
                log.exception("could not limit %s to %s MiB", name, cap)
        return held, left

    def observe_pair(self) -> None:
        if self.pair_action and self.pair_action.is_alive():
            return  # starting or stopping; the thread owns the state
        self.pair = interactive.state(self.cfg)
        self.gate.set_loaded(interactive.loaded_model(self.cfg))
        up = self.pair == "up"
        self.gate.set_ok(self.cfg.llm_backend, up)
        self.gate.set_ok(self.cfg.asr_backend, up)

    def observe_services(self) -> None:
        for name, svc in self.cfg.services.items():
            t = self.svc_action.get(name)
            if t and t.is_alive():
                continue
            st = interactive.service_state(self.cfg, svc)
            if st == "up" and self.svc_state[name] != "up":
                self.svc_up_at[name] = time.time()
            self.svc_state[name] = st
            self.gate.set_ok(svc.backend, st == "up")

    # -- actions ----------------------------------------------------------
    def _pair_thread(self, fn, label: str) -> None:
        def run():
            try:
                fn()
                self.store.event(None, label)
            except Exception as exc:  # recorded, retried next tick
                self.store.event(None, f"{label} failed: {exc}")
                log.exception(label)
        self.pair_action = threading.Thread(target=run, daemon=True)
        self.pair_action.start()

    def stop_pair(self) -> None:
        self.pair = "stopping"
        self.gate.set_ok(self.cfg.llm_backend, False)
        self.gate.set_ok(self.cfg.asr_backend, False)

        def go():
            left = self.gate.close_and_drain(self.cfg.drain_seconds)
            if left:
                self.store.event(None, f"stopping pair with {left} request(s) still in flight")
            try:
                interactive.stop(self.cfg)
            finally:
                self.gate.reopen()
        self._pair_thread(go, "interactive pair stopped")

    def start_pair(self, model: str) -> None:
        self.pair = "starting"
        self._pair_thread(lambda: interactive.start(self.cfg, model),
                          f"interactive pair started with {model}")

    def swap_model(self, model: str) -> None:
        """Let in-flight requests finish, then recreate the llm with `model`."""
        self.pair = "starting"
        self.gate.set_ok(self.cfg.llm_backend, False)

        def go():
            left = self.gate.close_and_drain(self.cfg.drain_seconds)
            if left:
                self.store.event(None, f"switching llm with {left} request(s) still in flight")
            try:
                interactive.swap(self.cfg, model)
            finally:
                self.gate.reopen()
        self._pair_thread(go, f"llm switched to {model}")

    def _service_thread(self, name: str, fn, label: str) -> None:
        def run():
            try:
                fn()
                self.store.event(None, label)
            except Exception as exc:
                self.store.event(None, f"{label} failed: {exc}")
                log.exception(label)
        t = threading.Thread(target=run, daemon=True)
        self.svc_action[name] = t
        t.start()

    def start_service(self, name: str) -> None:
        svc = self.cfg.services[name]
        self.svc_state[name] = "starting"
        self._service_thread(name, lambda: interactive.start_service(self.cfg, svc),
                             f"service {name} started")

    def stop_service(self, name: str) -> None:
        svc = self.cfg.services[name]
        self.svc_state[name] = "stopping"
        self.gate.set_ok(svc.backend, False)  # later requests wait for the next start
        self._service_thread(name, lambda: interactive.stop_service(self.cfg, svc),
                             f"service {name} stopped")

    def services_view(self, now: float):
        out = []
        for name, svc in self.cfg.services.items():
            last = max(self.gate.used_at.get(svc.backend, 0.0), self.svc_up_at.get(name, 0.0))
            out.append(scheduler.Svc(
                name, self.svc_state[name], svc.vram_mib,
                waiting=self.gate.waiting_on[svc.backend], in_flight=self.gate.busy_on[svc.backend],
                idle_seconds=now - last if last else 0.0, idle_limit=svc.idle_seconds))
        return out

    def wanted_model(self, now: float) -> str:
        """Choose the model for active service demand, waiting requests, or the hold."""
        default = self.cfg.default
        for svc in self.cfg.services.values():
            if svc.fallback_model and (self.gate.waiting_on[svc.backend] or self.gate.busy_on[svc.backend]):
                return svc.fallback_model
        if self.cfg.reserved(now):
            return default  # requests for another model wait for the window to end
        waiting = {m: n for m, n in self.gate.waiting_for.items() if n > 0}
        if waiting:
            if self.gate.loaded in waiting:
                return self.gate.loaded
            return max(waiting, key=waiting.get)
        if any(self.svc_state[n] == "down" and self.gate.waiting_on[s.backend]
               for n, s in self.cfg.services.items()):
            return default
        recent = {m: t for m, t in self.gate.asked_at.items()
                  if now - t < self.cfg.hold_minutes * 60}
        return max(recent, key=recent.get) if recent else default

    def apply(self, actions) -> None:
        for act in actions:
            kind = act[0]
            if kind == "grant_lease":
                self.store.grant_lease(act[1], act[2])
            elif kind == "start_job":
                job = self.store.get(act[1])
                backfill = len(act) > 3 and act[3] == "backfill"
                if not os.path.isdir(job.cwd):
                    self.store.update(job.id, status="failed", ended_at=time.time())
                    self.store.event(job.id, f"not started: its directory {job.cwd} is gone")
                    continue
                if len(act) > 2 and act[2] is not None:
                    self.store.update(job.id, cpus=act[2])
                    job = self.store.get(job.id)
                try:
                    runner.start(self.cfg, job)
                except Exception as exc:
                    self.store.event(job.id, f"could not start: {exc}")
                    log.exception("start %s", job.id)
                    continue
                self.store.update(job.id, status="running", started_at=time.time(), stop_request=None,
                                  backfill=backfill)
                self.store.event(job.id, "started ahead of the first in line, on its estimate"
                                 if backfill else "started")
            elif kind == "stop_job":
                job = self.store.get(act[1])
                self.store.update(job.id, status="stopping", stop_request=act[2])
                runner.stop(job)
                self.store.event(job.id, f"stopping ({act[3] if len(act) > 3 else act[2]})")
            elif kind == "stop_pair":
                self.stop_pair()
            elif kind == "start_pair":
                self.start_pair(act[1])
            elif kind == "swap_model":
                self.swap_model(act[1])
            elif kind == "start_service":
                self.start_service(act[1])
            elif kind == "stop_service":
                self.stop_service(act[1])

    # -- loop -------------------------------------------------------------
    def tick(self) -> None:
        self.reconcile_jobs()
        self.reconcile_leases()
        self.observe_pair()
        self.observe_services()
        # Cancels of running jobs go out before scheduling.
        for job in self.store.jobs(("running",)):
            if job.stop_request == "cancel":
                self.store.update(job.id, status="stopping")
                runner.stop(job)
        card, total, used, busy = read_card(self.cfg)
        now = time.time()
        want = self.wanted_model(now)
        self.store.set_kv("last_interactive_at", self.gate.last_interactive_at)
        active = self.store.jobs(ACTIVE)
        leases = self.store.leases()
        cpu_view, mem_view = self.host_view(active, leases)
        queued = [j for j in self.store.jobs(("queued",)) if j.stop_request != "cancel"]
        # Schedule on learned run times (the guess corrected by the record), not --expect.
        if now - self.model_at >= ESTIMATE_SECONDS:
            self.store.prune_chunk_marks(now - 7 * 86400)
            try:
                self.model = estimates.fit(estimates.runs_from(self.store.db))
            except Exception:
                log.exception("learning run times failed; using --expect as given")
                self.model = None
            try:
                self.mem_model = estimates.fit_memory(estimates.memory_runs_from(self.store.db))
            except Exception:
                log.exception("learning memory peaks failed; counting declarations")
                self.mem_model = None
            self.model_at = now
        load = sum(self.box_load(active, leases, cpu_view)) if cpu_view else None
        self.learned, self.charged = {}, {}
        queued, active_v, leases = (self._learned(hs, load) for hs in (queued, active, leases))
        view = scheduler.View(
            now=time.time(),
            queued=queued,
            active=active_v,
            pair=self.pair,
            last_interactive_at=self.gate.last_interactive_at,
            vram_total_mib=total, vram_used_mib=used,
            take=bool(self.store.get_kv("take", False)),
            demand_pending=self.gate.waiting_interactive > 0,
            loaded=self.gate.loaded, want=want,
            services=self.services_view(now),
            reserved=self.cfg.reserved(now),
            cpu=cpu_view, mem=mem_view, leases=leases,
            marks={j.key: self.store.chunk_marks(j.id, j.started_at) for j in active_v if j.started_at},
            learned=self.learned, mem_held=self.mem_held,
        )
        pair_busy = self.pair_action is not None and self.pair_action.is_alive()
        vram = {m.name: m.vram_mib for m in self.cfg.model_table().values()}
        why: dict = {}
        actions = scheduler.decide(view, self.cfg.margin_mib, vram,
                                   self.cfg.hold_minutes, self.cfg.preempt_on_interactive, why)
        if pair_busy:
            actions = [a for a in actions if a[0] not in ("stop_pair", "start_pair", "swap_model")]
        svc_busy = {n for n, t in self.svc_action.items() if t.is_alive()}
        actions = [a for a in actions if not (a[0] in ("start_service", "stop_service") and a[1] in svc_busy)]
        self.apply(actions)
        self.record_sample(now, view, why, busy)
        self.store.set_kv("daemon", {"at": time.time(), "pair": self.pair,
                                     "vram_total_mib": total, "vram_used_mib": used,
                                     "busy_pct": busy, "card": card, "in_flight": self.gate.in_flight, "waiting": self.gate.waiting,
                                     "waiting_interactive": self.gate.waiting_interactive,
                                     "model": self.gate.loaded, "want": want,
                                     "waiting_for": dict(self.gate.waiting_for),
                                     "services": {n: self.svc_state[n] for n in self.cfg.services},
                                     "reserved": self.cfg.reserved(now),
                                     "waiting_on": why,
                                     "estimates": {k: list(v) for k, v in self.learned.items()},
                                     "estimates_summary": self.model.summary() if self.model else None,
                                     "mem_charged": dict(self.charged),
                                     "projection": {k: list(v) for k, v in
                                                    scheduler.project(view, self.cfg.margin_mib).items()},
                                     "cpu": {"cores": [list(c) for c in cpu_view.cores],
                                             "busy": [round(b, 3) for b in cpu_view.busy],
                                             "reserve": cpu_view.reserve,
                                             "lease_reserve": cpu_view.lease_reserve},
                                     "mem": {"total_mib": mem_view.total_mib,
                                             "available_mib": mem_view.available_mib,
                                             "margin_mib": mem_view.margin_mib,
                                             "unrealized_mib": mem_view.unrealized_mib,
                                             "queue_mib": mem_view.queue_mib,
                                             "queue_cap_mib": mem_view.queue_cap_mib}})

    def _record_lease(self, lease, ended=None) -> None:
        self.seen_leases.pop(lease.id, None)
        usage = self.lease_usage.pop(lease.id, {})
        # A `ws run` under its own name, so run times and peaks are learned by it.
        name = lease.name if lease.kind == "run" else f"{lease.kind} {lease.name}"
        self.store.attempt("lease", lease.id, "ended" if lease.granted_at else "gave up",
                           ended or time.time(), usage, name=name,
                           started_at=lease.granted_at or lease.requested_at,
                           cores=lease.cores, mem_mib=lease.mem_mib, vram_mib=0,
                           priority=lease.priority, expect_seconds=lease.expect_seconds)

    def _learned(self, holders, load):
        """`holders` with expect_seconds set to the learned upper (P80) run time, which the
        scheduler plans on; the typical one is kept for the status page. pytest keeps its
        own: it is the fast lane, never projected."""
        out = []
        for h in holders:
            got = None if getattr(h, "fast", False) else estimates.predict(
                self.model, h.name, estimates.where_of(getattr(h, "argv", None) or [], h.cwd or ""),
                h.expect_seconds, load)
            if got:
                self.learned[h.key] = (round(got[0]), round(got[1]))
                h = dataclasses.replace(h, expect_seconds=max(1, round(got[1])))
            # Memory: its name's largest peak, padded, or what it already uses if that is more.
            charge = None if getattr(h, "fast", False) else estimates.memory_charge(
                self.mem_model, h.name, estimates.where_of(getattr(h, "argv", None) or [], h.cwd or ""),
                h.mem_mib)
            if charge is not None:
                charge = min(h.mem_mib, max(charge, self.mem_used.get(h.key, 0)))
                if charge < h.mem_mib:
                    self.charged[h.key] = charge
                    h = dataclasses.replace(h, mem_mib=charge)
            # A pytest may use more than it declared, up to its limit: count what it uses.
            elif getattr(h, "fast", False) and self.mem_used.get(h.key, 0) > h.mem_mib:
                self.charged[h.key] = self.mem_used[h.key]
                h = dataclasses.replace(h, mem_mib=self.mem_used[h.key])
            out.append(h)
        return out

    @staticmethod
    def box_load(active, leases, cpu_view):
        """(Cores held by managed work, busy-ness of the rest): what a sample records, and
        their sum is the load run times are learned against."""
        assigned = {c for h in list(active) + [l for l in leases if l.status == "granted"]
                    for c in (h.cpus or ())}
        cores = cpu_view.cores if cpu_view else []
        unmanaged = sum(b for core, b in zip(cores, cpu_view.busy if cpu_view else [])
                        if not set(core) & assigned)
        return sum(1 for core in cores if set(core) & assigned), unmanaged

    def record_sample(self, now, view, why, busy) -> None:
        """The whole box once a minute, so later reviews can see what was binding."""
        if now - self.sample_at < SAMPLE_SECONDS:
            return
        self.sample_at = now
        held = [l for l in view.leases if l.status == "granted"]
        holders = list(view.active) + held
        cores_held, unmanaged = self.box_load(view.active, view.leases, view.cpu)
        self.store.sample(
            now, cores_held=cores_held,
            unmanaged_busy=round(unmanaged, 2),
            mem_available_mib=view.mem.available_mib if view.mem else None,
            mem_declared_mib=sum(h.mem_mib for h in holders),
            mem_unrealized_mib=view.mem.unrealized_mib if view.mem else None,
            mem_pressure=view.mem.pressure_some if view.mem else None,
            mem_pressure_full=view.mem.pressure_full if view.mem else None,
            queue_mib=view.mem.queue_mib if view.mem else None,
            queue_cap_mib=view.mem.queue_cap_mib if view.mem else None,
            vram_used_mib=view.vram_used_mib, gpu_busy_pct=busy, pair=view.pair, model=view.loaded,
            running=len(view.active), queued=len(view.queued), leases_held=len(held),
            leases_waiting=len(view.leases) - len(held), waiting_on=json.dumps(why) if why else None)
        self.store.prune_samples(now - SAMPLE_KEEP_DAYS * 86400)
        self.store.record_mem_use(now, [(k, u, self.mem_held.get(k)) for k, u in self.mem_used.items()],
                                  now - MEM_USE_KEEP_DAYS * 86400)

    def publish_page(self) -> None:
        if time.time() - self.page_at < self.cfg.page_seconds:
            return
        self.page_at = time.time()
        try:
            table = self.cfg.model_table()
            pair_mib = table[self.gate.loaded].vram_mib if self.gate.loaded in table else table[self.cfg.default].vram_mib
            text = page.render(board.snapshot(self.cfg, self.store), pair_mib)
            page.publish(text, [os.path.expanduser(d) for d in self.cfg.page_dirs])
        except Exception:
            log.exception("status page")

    def run(self) -> None:
        proxy.serve(self.gate, self.cfg.listen, self.cfg.llm_port, self.cfg.llm_backend, self.cfg.resolve)
        proxy.serve(self.gate, self.cfg.listen, self.cfg.asr_port, self.cfg.asr_backend)
        for svc in self.cfg.services.values():
            proxy.serve(self.gate, self.cfg.listen, svc.port, svc.backend)
        self.listen_for_wakes()
        if not cpu.cpuset_enforced():
            log.warning("cpuset is not delegated to the user manager: jobs are pinned by affinity "
                        "only, and AllowedCPUs= is ignored (README, Setup)")
        # One reading of the cores before the first decision, so a restart on a busy
        # machine does not see idle cores.
        self.meter.sample()
        time.sleep(1.5)
        self.store.event(None, "broker started")
        while True:
            try:
                self.tick()
                self.publish_page()
            except Exception:
                log.exception("tick")
            self.wake.wait(self.cfg.tick_seconds)
            self.wake.clear()

    def listen_for_wakes(self) -> None:
        """A lease request pokes the wake socket, so it is granted without waiting a tick."""
        path = self.cfg.wake_path
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        sock.bind(str(path))

        def loop():
            while True:
                sock.recv(16)
                self.wake.set()
        threading.Thread(target=loop, daemon=True).start()
