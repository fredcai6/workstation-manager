# workstation-manager

Shares this workstation between the work on it. A broker hands out physical CPU
cores, memory and the AMD GPU: batch jobs wait in a queue, foreground work (pytest
runs, `ws run`) takes a lease, and each runs pinned to its own cores with its memory
declared. The GPU also has an always-wanted interactive tier (a local LLM and a
speech-recognition server): the broker lends the card to batch when the tier is idle
and fronts the LLM/ASR ports so callers wait instead of failing while it is lent
out. Python standard library only; Linux, AMDGPU, Docker and systemd user units.

Why cores: on this 12-core Ryzen 9900X, memory-bound fits ran fastest as four
single-core jobs pinned to alternating CCDs (1201 passes/h). The usual overloaded
state reached 750-900, and pinning to SMT siblings cost 35% (2026-10-15 sweep,
`scratch/v35/perf/RESULTS_20261015.md`). Why memory: on 2026-10-30, 21 fits at
~2.6 GB each ran the 59 GB box out of memory and restarted it.

## Using it

```
ws status [--json]                    card, cores, memory, leases, queue
ws submit --cores 4 --mem 8G --expect 2h [--vram 18G] [--priority N] --name NAME -- CMD...
                                      queue a job
ws run --cores 4 --mem 8G --expect 20m [--priority N] -- CMD...
                                      wait in the same queue, then run here, in the foreground
ws queue [--json]                     broker state only
ws cancel ID
ws log ID                             path of a job's log
ws take / ws release                  operator override: stop everything / resume
```

`--expect` is how long it should run (2h, 90m, 1h30m; required, or set `WS_EXPECT`,
which launcher scripts pass through). Guess; the broker corrects it. It learns from
finished runs how far off guesses are (`workstation_manager/estimates.py`): overall,
by where the work runs from, by its name and name stem, by the size of the guess (up to
4 h; longer ones are corrected like a 4 h one), and by how loaded the box is, each shrunk toward the overall when its record is thin. It
schedules on the learned upper time (P80). Once a job has run three chunks, its
forecast blends that estimate with its chunk pace this run, each weighted by how well
it is known: the estimate at first, nearly all pace once a good part of the chunks have
passed. When the chunk count goes back (a second list of work), the pace starts over on
the new list. The chunks left are taken at the average
pace so far, or slower if a straight line through the chunk times says they are getting
longer, never quicker. The page shows the time left on that forecast. On the
11-12 record that cut the median error of later runs from 3.6x to 2.7x, and 78% of
runs ended within the P80. The estimate places the work on the page's timeline, lets
a short job fill a gap ahead of the first in line, and decides what counts as small
work; nothing is stopped for running over unless it went ahead that way. `ws submit` and
`ws run` print what earlier runs of the same name took and peaked at. Without
`--name`, work is named after its folder and script (`cfb-oracle: fit.py`).

`--cores` counts physical cores (default 1); each comes with both of its SMT
siblings. `--mem` is peak memory and is required: it is enforced (MemoryMax, no
swap), so a job or command that goes past it is killed, and a killed job is not
retried. `--vram` (default none) makes it a GPU job.

A submitted job runs from the directory it was submitted in, with the submitter's
environment. `ws run` runs the command directly, with its terminal, and returns its
exit code. Inside a job or a lease, `ws run` just runs the command: that work is
already accounted for.

The old `gpu` command was retired on 2026-11-11; every caller now uses `ws`. Jobs
submitted under it before then still show as `gpu-job-N` with VRAM only.

Every pinned process gets `WS_JOB_CPUS` (its logical CPUs, e.g. `0,6,12,18`),
`WS_JOB_CORES` and `WS_JOB_THREADS` (both hardware threads of each core, so twice the
cores). `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` are set to the
core count unless already set. Size a compute-bound pool (simulation, bootstraps,
rendering) from `WS_JOB_THREADS`; it gets the second thread of each core for nothing.
Size a memory-bound one (csta scans and filters) from `WS_JOB_CORES`: on those, two
workers sharing a core lost 35% against two on separate cores (benchmark 2026-10-15,
scratch/v35/perf). `ws submit` and `ws run` print how many threads earlier runs of the
name kept busy.

### pytest

Every pytest run on the machine takes a lease. `PYTEST_PLUGINS=ws_pytest`, with
`pytest_hook/` on `PYTHONPATH` (both set in `~/.bashrc`), loads
`pytest_hook/ws_pytest.py` in every venv. Before collection, the run waits for its
cores and pins itself to them, and its xdist workers inherit them. The lease ends
with the run.

- It asks for 1 core and 2 GB. `-n N` asks for N cores, and `-n auto` asks for
  `pytest_auto_cores` (4) and runs that many workers. `WS_PYTEST_CORES=3` and
  `WS_PYTEST_MEM=8G` override.
- A run that waits prints one line saying so; `ws status` shows who holds the cores.
  After `lease_wait_seconds` (15 min) it runs anyway, unpinned, and says so. When
  the broker is not running it runs unpinned at once.
- No lease is taken for `--collect-only`, `--help`, xdist workers, runs inside a
  job or lease, or with `WS_PYTEST=0` or `-p no:ws_pytest`.
- Each run is held to `pytest_mem_max_mib` (8 GB), or to `WS_PYTEST_MEM` if that is
  more, by a systemd scope of its own (`ws-pytest-PID`). Past it the kernel kills
  inside the run, and the run says so. What it uses above its declaration is counted
  as it grows. Tests should be far smaller. A validation run that needs full history
  is marked `slow`, skipped by default, and run through the queue:
  `ws run --mem SIZE --expect TIME -- python -m pytest -m slow ...`.

### The job contract

- **Save progress about every 10 minutes and resume from it.** A job can be stopped
  at any moment (operator take, reboot, power loss) and is simply rerun with the
  same command.
- **Stop on SIGTERM.** The job gets its grace period (`--grace`, default 60 s)
  before SIGKILL.
- **Declare cores, memory and VRAM** with `--cores`, `--mem` and `--vram`. A job
  starts only when the declared budget and the measurements both have room.
- **Containers:** add `--label "$WS_JOB_LABEL"` to `docker run`, so a stopped job
  cannot leave a container holding VRAM. Also add `--cpuset-cpus "$WS_JOB_CPUS"`
  and `--memory "${WS_JOB_MEM_MIB}m"`: a container runs under Docker, not in the
  job's unit, so the job's pinning and memory cap do not reach it.
- **Report progress** by printing `chunk N/M` (optionally with `NN%`) on a line, or
  by calling `ws progress --chunk N/M --pct P`. Keep chunks under 4 hours.
  Chunk lines are what tighten the forecast of when the job will be done.
- **Failures:** a failing exit is retried up to `--retries` times (default 2).
  Running out of declared memory or VRAM is not retried. A stop, a reboot or a power
  loss is an interruption: the job goes back to the front of the queue, and it
  doesn't count as a failure.

The status page shows the card and who holds its VRAM, each core and who holds it
(or how busy unmanaged work keeps it), memory by holder and the room left for new
work, the leases, each running job's priority, progress and last output line, the
queue in the order it will start (with each job's priority and what is holding it
up: cores, memory, VRAM, or the job ahead of it), finished jobs and the last day of
events. `ws status` shows the same. The broker rewrites the page every 30 s into each
directory in `page_dirs`.

### What gets recorded

`broker.db` in the state dir keeps, besides jobs, leases and events:

- `attempts`: one row per run of a job (each attempt) and per lease, with what it
  declared (cores, memory, VRAM, priority), its outcome, and what it used: CPU
  seconds and peak memory, its containers included. A job's end also gets an event
  such as `used 1.6 of 2 cores, peak 10.2 of 16.0 GB over 2.0h`. Use it to size
  `--mem` and `--cores`.
- `samples`: the whole box once a minute (cores held, unmanaged load, memory
  available, declared and declared-but-unused, memory pressure, VRAM, the pair, queue
  length) and what held up each waiting job and lease. Kept 180 days.

A unit that ends within 30 s of starting with no exit record (its directory was
removed, say) counts as a failed attempt, not an interruption, so it is retried
`--retries` times and then fails. A job whose directory is gone is not started.

## How cores and memory are shared

- **Physical cores, alternating CCDs.** A holder gets whole cores, least busy first,
  in the order 0, 6, 1, 7, ... (each with its sibling, 12, 18, 13, 19, ...).
  Each job's unit and each `ws run` scope also carries `AllowedCPUs=` its cores, so
  nothing inside it can widen its affinity. That takes the cpuset controller, delegated
  to the user manager (Setup); without it the broker logs a warning at start and
  pinning is affinity alone. Either way, nothing stops unmanaged processes from
  running on a held core.
- **Room.** The queue (jobs and `ws run`) never takes the last `reserve_cores` (1):
  it is left for the desktop, agents, the interactive pair and the broker. pytest runs
  share it: they are rare and short, so a few minutes of two things on one core costs
  little. A pytest counts declarations only, so it starts at once unless managed work
  holds every core. (`lease_reserve_cores`, default 0, would keep cores for pytest
  alone.) The queue also counts cores that unmanaged work keeps busy (smoothed over
  about 30 s) against its room, beyond the reserve, so it waits rather than piling onto
  an overloaded box.
- **Small lane.** `small_lane_cores` (2) are only for small work: at most that many
  cores, planned to end within `small_job_seconds` (30 min). Small work fills them
  first and can use the rest too; other work never takes them. Small work that fits
  in the lane starts even while a bigger job waits at the head of the queue, since it
  takes nothing that one could use, so short runs keep moving behind long ones.
- **Memory.** A holder starts only when its declaration fits both the budget
  (MemTotal less `mem_margin_mib`, 8 GB) and what is measured: MemAvailable less the
  margin. Memory running holders declared but have not used yet is not held back again:
  each is capped at its declaration, and most peak near half of it. Each holder is
  counted at the largest peak its name has reached, plus 10%, once the name has 3 runs
  behind it; a new name at its stem's largest peak plus 20% (`cfb-fit-L-2025` by
  `cfb-fit-L`); otherwise at its declaration. Never more than the declaration, and
  never less than what a running one uses now. Out of time on the 11-21 record, runs
  declaring 16 GB or more peaked within it 99.5% of the time, and steady heavy work is
  counted far below what it asks (`cfb-entry-fit-L-2023`: 28 GB declared, 19 GB counted).
  The kill limit stays at the declaration.
- **Memory pressure.** The broker reads memory pressure (the share of the last 10 s
  that work stalled waiting for memory) on the user manager's cgroup, the one
  systemd-oomd watches. Nothing queued starts while it is 10% or more
  (`mem_pressure_hold_pct`). At 20% of full stalls (`mem_pressure_stop_pct`), or with
  MemAvailable under half the margin, one running job is requeued, lowest priority and
  then newest, one at a time, with its usual grace. That is well ahead of systemd-oomd,
  which SIGKILLs whatever in the user manager reclaims most (a job, an agent, the
  desktop) at 50% for 20 s. pytest runs are not held by it.
  Each minute's sample records both `some` (`samples.mem_pressure`) and `full`
  (`samples.mem_pressure_full`).
- **Shared memory limit.** Jobs, `ws run` commands and pytest runs all run in one
  systemd slice (`queue_slice`, `ws.slice`) with a memory limit of its own, on top of
  each one's. The broker keeps that limit at what the rest of the box leaves: total less
  what is used outside the queue and `queue_guard_mib` (2 GB), and at most total less
  `queue_outside_mib` (11 GB). At 95% of it one job is requeued, chosen as above. If the
  limit is reached first, the kernel kills inside the slice, not a terminal, an agent or
  the desktop, and a job killed that way within its own limit is requeued, not failed.
  Jobs' containers run under Docker, outside the slice: they keep their own `--memory`
  cap, and what they hold comes off the shared limit. `ws status` and `samples`
  (`queue_mib`, `queue_cap_mib`) show it.
- **Memory over time.** `mem_use` records what each running job and lease holds, once a
  minute, for 60 days.
- **Order.** One queue holds jobs and `ws run` commands: highest `--priority` first
  (default 0; `ws priority ID N` changes a job's). Within a priority the highest
  `(waited + run time) / run time` goes first, on the typical run time learned from
  the record: short work moves up within minutes, and long work climbs as it waits.
  pytest runs are the fast lane: they go first, first come first served, even during
  a take. A later job may go ahead of the first in line when its `--expect` has it
  done before that one could start; if it then runs over while the first waits, it is
  stopped and requeued. When the first in line cannot fit, on the card,
  in memory or on the cores, running jobs of lower priority are stopped and requeued,
  newest first, until it would, and no more than it needs, counting only the memory
  they really hold as freed (never in a reserve window;
  a `ws run` is never stopped, but one with priority can stop jobs), so give priority only to work that
  should interrupt others, and only to jobs that resume. A later job may start ahead of the
  head only if the head would still fit once running work is gone, in every
  resource the later job uses. A CPU-only job neither waits for the pair nor sends
  it away.
- **Wake-ups.** A new lease or job pokes the broker's socket (`wake.sock` in the
  state dir), so a lease is granted on the next tick, about a second later, instead
  of after the 5 s wait.

## How the card is shared

- **The interactive pair:** `interactive-llm-1` (:8005) and `interactive-asr-1`
  (:8006), serving chat, voice notes and tutoring clients. The model, image and
  flags come from the env file (`LLM_IMAGE`, `LLM_MODEL_FILE`, `LLM_EXTRA_ARGS`, ...);
  set `pair_vram_mib` to what the pair measures.
- **Batch takes the card** once no assistant request (`X-GPU-Hold: 1`) has arrived for 30 minutes,
  and only for a job the card is what holds up: one that doesn't fit beside the pair
  and has its cores and memory. A job waiting on memory or cores leaves the pair up.
  The broker lets in-flight requests finish (up to 2 minutes), stops the pair, and
  runs jobs in queue order. A later job may start beside others only if it
  doesn't delay the job at the head of the queue.
- **The pair comes back** when it fits beside the running jobs and the first job in line that needs VRAM.
- **Switching models:** with `[models.*]` in the config, the LLM slot can run any of
  several models. The default stays resident. A request that names another model
  (by name or alias, in the JSON `"model"` field or as `?model=` on a GET such as
  `/props`) waits while the broker swaps it in, and that model stays until no
  request has named a different one for `hold_minutes`. Requests naming no
  registered model (e.g. `"local"`) are served by whatever is loaded. Only the LLM
  is recreated; the transcriber keeps running.
- **Reserve windows:** `reserve_windows = ["07:30-08:00"]` keeps the pair up with the
  default model at times you expect to use it (local time). No job starts that wouldn't
  fit beside it, the pair isn't stopped for batch, and requests naming another model
  wait for the window to end. Running jobs are left alone: a fit that holds the whole
  card keeps it, and the pair comes up once there's room.
- **On-demand services:** a `[services.NAME]` table gives a GPU server its own port
  (e.g. an OCR model on :8007, `ocr:8007` through the gate) without holding VRAM
  between uses. The first request starts it (the compose service of the same name,
  under its own profile) and waits until it is up. It stops after `idle_seconds`
  without a request, or after 10 s idle when its room is needed by a model swap or
  the head of the queue. A waiting request ends a model's hold, so the slot goes
  back to the default to make room. It starts ahead of queued batch, and no batch
  job starts that would keep a waiting one out. A service can set `fallback_model`
  to a registered model that leaves it enough VRAM. The broker uses that model
  while service requests are waiting or in flight, including during reserve windows.
  Its callers don't reset the hold.
  Measured: a cold start plus one page is ~13 s; handing the room back to the 27B
  is ~12 s.
- **No preemption:** an assistant request does not evict batch work
  (`preempt_on_interactive = false`).
- **Requests wait:** any request to :8005/:8006 waits while the pair is down, and
  goes through once it is back. `/health` answers 503 at once instead of waiting.
- **Only assistant use holds the card:** a request sent with `X-GPU-Hold: 1` (the owner
  talking to the assistant) resets the 30-minute hold; nothing else does, whatever its
  origin. The hold runs from the last such request and survives broker restarts.

Measured on a 32 GB Radeon AI PRO R9700, with Qwen3-ASR 1.7B as the transcriber:

| LLM | ASR context | pair VRAM | room for batch beside it | cold load |
|---|---|---|---|---|
| Qwen3.8 27B Q4_K_M, 64k context, 16 slots | 32k | 29.2 GB | ~1.5 GB | ~22 s |
| Nemotron-Labs Dory 1.0 4B Q5_K_M, 32k context, 4 slots | 32k | 14.9 GB | ~16 GB | ~3 s |
| the same Dory | 8k | 12.0 GB | ~19 GB | ~3 s |

The ASR context only has to hold one request. A 2-minute chunk is ~1.6k audio tokens
(about 13 per second), plus the transcript (at most ~0.6k for very fast speech) and any
biasing vocabulary (~1.8k tokens for 4,000 characters); the worst case measured 3.7k of 8k.

`docker pause` frees no VRAM, so a paused job still blocks the card.

## Layout

| Path | What |
|---|---|
| `workstation_manager/scheduler.py` | the scheduling rules, as one pure function |
| `workstation_manager/daemon.py` | the broker loop (`ws daemon`) |
| `workstation_manager/cpu.py` | core topology, the load meter, memory, pinning |
| `workstation_manager/lease.py` | leases: what `ws run` and the pytest hook wait for |
| `pytest_hook/ws_pytest.py` | the pytest plugin |
| `workstation_manager/memcap.py` | the memory limit on a pytest run |
| `workstation_manager/proxy.py` | the :8005/:8006 front door |
| `workstation_manager/runner.py` | jobs as transient systemd user units (`ws-job-N`) |
| `workstation_manager/board.py`, `page.py` | broker state for `ws status` and the status page |
| `workstation_manager/store.py` | state in `~/.local/state/workstation-manager/broker.db` |
| `workstation_manager/config.py` | defaults; override in `~/.config/workstation-manager/config.toml` |
| `interactive/docker-compose.yml` | the pair, plus `gate`, which holds the `llm`/`asr` names on Journal's network |
| `interactive/check-journal.sh` | end-to-end chat and voice-note check through Journal |
| `deploy/workstation-manager.service` | systemd user unit |
| `deploy/config.example.toml` | every setting, for `~/.config/workstation-manager/config.toml` |

## Setup

```
ln -s "$PWD/ws" ~/.local/bin/ws
cp deploy/config.example.toml ~/.config/workstation-manager/config.toml   # then edit
ln -s "$PWD/deploy/workstation-manager.service" ~/.config/systemd/user/
systemctl --user enable --now workstation-manager
loginctl enable-linger "$USER"     # so the broker and jobs run without a login
# so AllowedCPUs= holds each job to its cores (takes effect at the next boot):
sudo mkdir -p /etc/systemd/system/user@.service.d
printf '[Service]\nDelegate=cpu cpuset io memory pids\n' | sudo tee /etc/systemd/system/user@.service.d/delegate-cpuset.conf
# every pytest run takes a lease (in ~/.bashrc, after the interactive guard):
export PYTHONPATH="$HOME/projects/workstation-manager/pytest_hook${PYTHONPATH:+:$PYTHONPATH}"
export PYTEST_PLUGINS=ws_pytest
```

Start the pair once with `docker compose -f interactive/docker-compose.yml
--env-file ENV --profile llm --profile asr up -d --no-build llm asr gate`
(build first if you have no `docker-llm` image); the broker manages it from then on.

## Operating

```
systemctl --user status workstation-manager        # broker
journalctl --user -u workstation-manager -f
systemctl --user restart workstation-manager       # jobs keep running; they are their own units
```

Restart the pair by hand only with the broker in a take, or it will undo you:
`ws take`, do the work, `ws release`.

## Tests

```
python3 -m pytest -q tests
```

`tests/test_live.py` runs real systemd units, pinning and a pytest run through the
hook against a private broker (its own state dir, the card stubbed).
