"""Parallel reduction of science frames with Ray (PUNCHLIST 38 and F2; not in IDL).

One Ray task per science frame, running the serial loop's own per-frame function
(:meth:`~firehose_pyro.echelle.pipeline.FirePipe.reduce_frame`: the science frame, then its
tellurics, and no tellurics if the science frame was skipped or failed, as in IDL). The same code
runs on a laptop (a local Ray started here, ``PipelinePrefs.ray_address = None``) and on a Slurm
cluster (``ray_address = 'auto'`` joins the Ray cluster that the batch script started;
docs/SLURM.md). Ray is optional (``pip install 'firehose-pyro[ray]'``): without it, or with
interactive checks switched on, :func:`run_pipeline` reports why and runs the serial loop.

Flow (:func:`run_parallel`, on the *coordinator*, i.e. the calling thread):

1. Frame selection and sky matching exactly as :meth:`FirePipe.run`.
2. **Shared calibrations first, serially**: wavelength solutions that several reductions would
   write (a ThAr ``ArcImg`` shared by science frames, a telluric arc shared by several telluric
   frames) are built once (:func:`~firehose_pyro.echelle.pipeline.prebuild_shared_arcs`), so tasks
   never write the same calibration file. Flats/orders/tilts are made before the run, as in a
   serial run (``ensure_calibrations``). Each frame's own OH solution is made in its task.
3. **Fan-out**: at most ``prefs.nworkers`` tasks in flight, submitted in serial order. A task gets a
   *copy* of its FireRecord plus file names (small); it reads its inputs from disk and writes its
   products to disk, and returns a :class:`FrameOutcome` (the :class:`ExposureResult`-s and the
   record fields that ``fire_get`` set on its copy). **Only the coordinator modifies the
   FireStruct**: it applies those field updates to the real record when the task's outcome
   arrives. With ``prefs.nod_orders`` the coordinator also passes the frame's nod-partner
   candidates (raw file names, :func:`firehose_pyro.echelle.nod.nod_candidates`), since a task's
   FireStruct holds only its own record.
4. **Tellurics shared by several science frames** are reduced once: a task claims each telluric
   from the run's :class:`RunControl` actor before reducing it, and skips it ("already visited")
   when another task has it or has finished it (serial: ``tellsdone``). A claim whose reduction did
   not finish is released, so a later frame tries again, as the serial loop would.
5. **Progress and messages**: tasks send ``('progress', frame, step, fraction)``,
   ``('status', frame, msg)`` and ``('siren', frame, msg, level)`` events to the actor (batched,
   at most ~10 pushes/s per task); the coordinator drains them every 0.1 s, logs the messages
   (prefixed with the frame) and calls ``callbacks.progress`` and ``callbacks.siren``. Live
   extraction plots and the interactive checks are not available in parallel runs.
6. **Cancel**: when ``cancel()`` returns True the coordinator sets the actor's stop flag (tasks
   stop at the next step boundary or extracted order: cooperative, so no half-written product),
   cancels tasks that have not started (``ray.cancel``), waits up to ``grace`` seconds for the
   running ones, then force-cancels what is left. Frames not submitted yet are not started.
   Record updates of a frame are applied only if its science reduction finished; the log lists
   the frames that finished.

Products are identical to a serial run (checked on J0910 2046/2047, docs/RUNNING.md), with one
documented exception: with ``clobber``, a ThAr solution shared by several science frames is built
once, tweaked with the first frame's OH lines (the serial loop rebuilds it for every frame; see
:func:`~firehose_pyro.echelle.pipeline.prebuild_shared_arcs`). Telluric claims differ from serial
only when two tasks need the same telluric at the same time: the second one skips it, trusting the
first; if the first fails, that telluric is not retried in this run.
"""
from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from firehose_pyro.echelle.pipeline import (
    PROGRESS_FINAL,
    PROGRESS_QUEUED,
    PROGRESS_START,
    ExposureResult,
    FirePipe,
    PipelineCallbacks,
    PipelinePrefs,
    PipelineResult,
    match_skies,
    prebuild_shared_arcs,
    select_frames,
)
from firehose_pyro.io.firestrct import FireRecord, FireStruct
from firehose_pyro.io.naming import fitnum

log = logging.getLogger(__name__)

RAY_MISSING = ("Parallel processing needs Ray, which is not installed (pip install 'firehose-pyro[ray]'); "
               "running serially.")
CANCEL_GRACE = 120.0           # s to wait for running tasks to stop cooperatively before force-cancelling them
POLL = 0.1                     # s between coordinator polls (task results, events, cancel)


class TaskStopped(BaseException):
    """Raised inside a task when the run was cancelled (a ``BaseException``, so the pipeline's
    "skip this exposure" guard does not swallow it)."""


# ---------------------------------------------------------------------------
# Ray availability and set-up
# ---------------------------------------------------------------------------
def import_ray():
    """The ``ray`` module, or None if it is not installed (or does not import)."""
    try:
        import ray
    except Exception:              # noqa: BLE001 - any import problem means "no Ray"
        return None
    return ray


def ray_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("ray") is not None


_RAY_CONFIG: tuple | None = None


#: Thread-count variables set to 1 in every Ray worker (see :func:`init_ray`).
WORKER_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                      "NUMEXPR_NUM_THREADS")


def init_ray(nworkers: int, address: str | None = None):
    """Start (or join) Ray. ``address=None``: a local Ray with ``nworkers`` CPUs; ``'auto'`` (or a
    ``host:port``): join a running cluster. A Ray started here with other settings is restarted;
    one started by someone else (``ray.init`` in a script or a test) is used as it is."""
    global _RAY_CONFIG
    ray = import_ray()
    if ray is None:
        raise RuntimeError(RAY_MISSING)
    cfg = (address, None) if address else (None, int(nworkers))
    if ray.is_initialized():
        if _RAY_CONFIG is None or _RAY_CONFIG == cfg:
            return ray
        ray.shutdown()
    # one core per task: keep numpy's BLAS (OpenBLAS / macOS Accelerate / MKL) single-threaded in the
    # workers, so N workers use N cores and don't oversubscribe a shared laptop or node
    renv = {"env_vars": {k: "1" for k in WORKER_THREAD_VARS}}
    if address:
        ray.init(address=address, runtime_env=renv)
    else:
        ray.init(num_cpus=max(1, int(nworkers)), include_dashboard=False, runtime_env=renv)
    _RAY_CONFIG = cfg
    return ray


def shutdown_ray() -> None:
    """Shut down a Ray started by :func:`init_ray` (no-op otherwise)."""
    global _RAY_CONFIG
    ray = import_ray()
    if ray is not None and _RAY_CONFIG is not None and ray.is_initialized():
        ray.shutdown()
    _RAY_CONFIG = None


def parallel_blockers(prefs: PipelinePrefs) -> list[str]:
    """Preferences that need the GUI inside a frame's reduction (not possible in a Ray task)."""
    out = []
    if prefs.chkwpix:
        out.append("slit-tilt inspection")
    if int(prefs.chkobj) in (1, 2, 3):
        out.append("interactive object finding")
    if prefs.chkext:
        out.append("extraction inspection")
    return out


# ---------------------------------------------------------------------------
# shared run state (a Ray actor in parallel runs; a plain object in tests)
# ---------------------------------------------------------------------------
class RunControl:
    """Telluric claims, the stop flag and the progress-event buffer of one parallel run."""

    def __init__(self, done: Sequence[str] = ()):
        self._lock = threading.Lock()
        self._claimed: dict[str, str] = {}
        self._done: set[str] = set(done)
        self._stop = False
        self._events: list = []

    def claim(self, key: str, owner: str) -> bool:
        """True if ``key`` (a telluric raw file) is free: then it is reserved for ``owner``."""
        with self._lock:
            if key in self._done or key in self._claimed:
                return False
            self._claimed[key] = owner
            return True

    def release(self, key: str, done: bool) -> None:
        with self._lock:
            self._claimed.pop(key, None)
            if done:
                self._done.add(key)

    def done(self) -> list[str]:
        with self._lock:
            return sorted(self._done)

    def request_stop(self) -> None:
        self._stop = True

    def stop_requested(self) -> bool:
        return self._stop

    def push(self, events: list) -> None:
        with self._lock:
            self._events.extend(events)

    def drain(self) -> list:
        with self._lock:
            out, self._events = self._events, []
        return out


class LocalTaskControl:
    """Task-side view of a :class:`RunControl` in the same process (tests, debugging)."""

    def __init__(self, control: RunControl):
        self.control = control

    def claim(self, key: str, owner: str) -> bool:
        return self.control.claim(key, owner)

    def release(self, key: str, done: bool) -> None:
        self.control.release(key, done)

    def stop_requested(self) -> bool:
        return self.control.stop_requested()

    def emit(self, event: tuple) -> None:
        self.control.push([event])

    def flush(self) -> None:
        pass


class RayTaskControl:
    """Task-side view of the run's :class:`RunControl` actor: events are batched (one push per
    ``flush_every`` s) and the stop flag is polled at most every ``stop_every`` s."""

    def __init__(self, actor, flush_every: float = 0.1, stop_every: float = 0.25):
        self.actor = actor
        self.flush_every, self.stop_every = flush_every, stop_every
        self._buf: list = []
        self._last_flush = self._last_stop = 0.0
        self._stop = False

    def claim(self, key: str, owner: str) -> bool:
        import ray
        self.flush()
        return bool(ray.get(self.actor.claim.remote(key, owner)))

    def release(self, key: str, done: bool) -> None:
        import ray
        ray.get(self.actor.release.remote(key, done))

    def stop_requested(self) -> bool:
        import ray
        now = time.monotonic()
        if not self._stop and now - self._last_stop >= self.stop_every:
            self._stop = bool(ray.get(self.actor.stop_requested.remote()))
            self._last_stop = now
        return self._stop

    def emit(self, event: tuple) -> None:
        self._buf.append(event)
        if time.monotonic() - self._last_flush >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self._buf:
            self.actor.push.remote(self._buf)
            self._buf = []
        self._last_flush = time.monotonic()


# ---------------------------------------------------------------------------
# the task
# ---------------------------------------------------------------------------
@dataclass
class FrameTask:
    """What a task needs (small: a record copy and names; inputs are read from disk)."""
    order: int                         # position in the serial order of the run
    index: int                         # record index in the coordinator's FireStruct
    record: FireRecord                 # a copy
    reduxdir: str
    rawdir: str | None
    prefs: PipelinePrefs
    prebuilt_arcs: dict[str, str | None] = field(default_factory=dict)
    label: str = ""
    #: nod-partner candidates (raw FITSFILE names, nearest first; ``prefs.nod_orders``), from the
    #: coordinator's FireStruct
    nod_candidates: list[str] | None = None


@dataclass
class FrameOutcome:
    """What a task returns: its exposure results and the FireRecord fields it changed."""
    order: int
    index: int
    frame: str
    exposures: list[ExposureResult] = field(default_factory=list)
    updates: dict = field(default_factory=dict)
    stopped: bool = False              # the run was cancelled while this task ran
    error: str = ""                    # the task itself failed (not an exposure)

    @property
    def science(self) -> ExposureResult | None:
        return next((e for e in self.exposures if e.kind == "science"), None)

    @property
    def status(self) -> str:
        sci = self.science
        if sci is not None:
            return sci.status
        return "cancelled" if self.stopped else "failed"


_NOT_TRACKED = ("hdr", "extra")


def record_state(rec: FireRecord) -> dict:
    """The FireRecord fields a task may change (``fire_get`` side effects), for :func:`record_updates`."""
    return {f.name: getattr(rec, f.name) for f in dataclasses.fields(rec) if f.name not in _NOT_TRACKED}


def record_updates(before: dict, rec: FireRecord) -> dict:
    now = record_state(rec)
    return {k: v for k, v in now.items() if before.get(k) != v}


def apply_updates(rec: FireRecord, updates: dict) -> None:
    for k, v in updates.items():
        setattr(rec, k, v)


class _TaskPipe(FirePipe):
    """A :class:`FirePipe` on one record copy, with telluric claims through the run's control."""

    def __init__(self, *args, control, **kwargs):
        super().__init__(*args, **kwargs)
        self.control = control

    def _claim_telluric(self, telfile: str) -> bool:
        return telfile not in self.tellsdone and self.control.claim(telfile, self._pframe)

    def _release_telluric(self, telfile: str, res: ExposureResult | None) -> None:
        self.control.release(telfile, telfile in self.tellsdone)


def reduce_frame_task(task: FrameTask, control) -> FrameOutcome:
    """Body of a parallel task (plain function: runs in a Ray worker, or in-process in tests).

    ``control``: :class:`RayTaskControl` or :class:`LocalTaskControl`. The task stops (returning
    what finished) when the run is cancelled, checked at each step boundary and extracted order.
    """
    from firehose_pyro.echelle.ordermask import use_row_cuts
    rec = task.record
    before = record_state(rec)
    frame = fitnum(rec.fitsfile)

    def check():
        if control.stop_requested():
            raise TaskStopped()

    def progress(fr, step, fraction):
        control.emit(("progress", fr, step, float(fraction)))
        if step not in PROGRESS_FINAL:
            check()

    cb = PipelineCallbacks(status=lambda msg: control.emit(("status", frame, msg)),
                           siren=lambda msg: control.emit(("siren", frame, msg, logging.ERROR)),
                           progress=progress)
    pipe = _TaskPipe(FireStruct([rec]), task.reduxdir, rawdir=task.rawdir, prefs=task.prefs, callbacks=cb,
                     control=control)
    pipe.prebuilt_arcs = dict(task.prebuilt_arcs)
    if task.nod_candidates is not None:
        pipe.nod_candidates_given[rec.fitsfile.strip()] = list(task.nod_candidates)
    result = PipelineResult()
    stopped = False
    try:
        with use_row_cuts(task.prefs.row_cuts):
            pipe.reduce_frame(result, rec)
    except TaskStopped:
        stopped = True
    finally:
        control.flush()
    return FrameOutcome(task.order, task.index, frame, list(result.exposures), record_updates(before, rec), stopped)


def _ray_task(task: FrameTask, actor) -> FrameOutcome:
    """The Ray remote function (module level, so workers import it by name)."""
    return reduce_frame_task(task, RayTaskControl(actor))


# ---------------------------------------------------------------------------
# executor (Ray) and coordinator
# ---------------------------------------------------------------------------
class RayExecutor:
    """Submits :class:`FrameTask`-s as Ray tasks and owns the run's :class:`RunControl` actor."""

    def __init__(self, prefs: PipelinePrefs, done: Sequence[str] = ()):
        self.ray = ray = init_ray(prefs.nworkers, prefs.ray_address)
        self.actor = ray.remote(RunControl).options(num_cpus=0).remote(list(done))
        self._fn = ray.remote(num_cpus=1, max_retries=0)(_ray_task)

    def submit(self, task: FrameTask):
        return self._fn.remote(task, self.actor)

    def wait(self, handles: list, timeout: float) -> list:
        if not handles:
            time.sleep(timeout)
            return []
        ready, _ = self.ray.wait(handles, num_returns=len(handles), timeout=timeout, fetch_local=False)
        return ready

    def result(self, handle) -> FrameOutcome:
        return self.ray.get(handle)

    def cancel(self, handle, force: bool = False) -> None:
        try:
            self.ray.cancel(handle, force=force)
        except Exception:          # noqa: BLE001 - already finished, etc.
            log.debug("ray.cancel failed", exc_info=True)

    def request_stop(self) -> None:
        self.ray.get(self.actor.request_stop.remote())

    def drain(self) -> list:
        return self.ray.get(self.actor.drain.remote())

    def done_tellurics(self) -> list[str]:
        return self.ray.get(self.actor.done.remote())

    def close(self) -> None:
        try:
            self.ray.kill(self.actor)
        except Exception:          # noqa: BLE001
            log.debug("could not kill the run-control actor", exc_info=True)


class ParallelRun:
    """Coordinator of one parallel run (see the module docstring). ``executor`` is a
    :class:`RayExecutor` (default) or a test double with the same methods."""

    def __init__(self, pipe: FirePipe, cancel: Callable[[], bool] | None = None, executor=None,
                 grace: float = CANCEL_GRACE):
        self.pipe = pipe
        self.cancel = cancel
        self.executor = executor
        self.grace = grace
        self.started: set[str] = set()
        self.finished: set[str] = set()
        self.outcomes: dict[int, FrameOutcome] = {}
        self._cancelled = False

    # ------------------------------------------------------------ events
    def _dispatch(self, events: list) -> None:
        cb = self.pipe.cb
        for ev in events:
            kind = ev[0]
            if kind == "progress":
                _, frame, step, fraction = ev
                if step in PROGRESS_FINAL or frame in self.finished:
                    continue        # finals come from the coordinator; drop late events of finished frames
                if step == PROGRESS_START:
                    self.started.add(frame)
                if cb.progress is not None:
                    cb.progress(frame, step, fraction)
            elif kind == "status":
                log.info("[%s] %s", ev[1], ev[2])
            elif kind == "siren":
                _, frame, msg, level = ev
                log.log(level, "[%s] %s", frame, msg)
                if cb.siren is not None:
                    cb.siren(f"[{frame}] {msg}")

    def _drain(self) -> None:
        try:
            self._dispatch(self.executor.drain())
        except Exception:          # noqa: BLE001 - messages are best effort
            log.debug("could not drain progress events", exc_info=True)

    # ------------------------------------------------------------ outcomes
    def _collect(self, handle, task: FrameTask) -> FrameOutcome:
        frame = fitnum(task.record.fitsfile)
        try:
            return self.executor.result(handle)
        except Exception as e:     # noqa: BLE001 - a task that died (or was cancelled)
            name = type(e).__name__
            if "Cancel" in name or self._cancelled:
                return FrameOutcome(task.order, task.index, frame, stopped=True, error=name)
            if self.pipe.prefs.raise_errors:
                raise
            log.error("fire_pipe: parallel task for %s failed: %s: %s", task.record.fitsfile, name, e)
            msg = f"task failed ({name}: {e})"
            return FrameOutcome(task.order, task.index, frame,
                                [ExposureResult(frame, "science", "failed", msg)], error=msg)

    def _apply(self, out: FrameOutcome) -> None:
        """Apply a task's outcome to the real FireStruct (coordinator only)."""
        sci = out.science
        if sci is None:                            # stopped before the science frame finished
            out.exposures, out.updates = [], {}
        else:
            apply_updates(self.pipe.fs[out.index], out.updates)
            rec = self.pipe.fs[out.index]
            tells = {fitnum(t): t for t in rec.get("tfiles", donotcalc=True)}
            for e in out.exposures:
                if e.kind == "telluric" and e.status == "done" and e.frame in tells \
                        and tells[e.frame] not in self.pipe.tellsdone:
                    self.pipe.tellsdone.append(tells[e.frame])
        self.outcomes[out.order] = out
        self.finished.add(out.frame)
        if self.pipe.cb.progress is not None:
            self.pipe.cb.progress(out.frame, out.status, 1.0)

    # ------------------------------------------------------------ run
    def run(self, targets: Sequence[str] | None = None, frames: Sequence[str | int] | None = None) -> PipelineResult:
        from firehose_pyro.echelle.ordermask import use_row_cuts
        pipe, prefs = self.pipe, self.pipe.prefs
        result = PipelineResult()
        selection = select_frames(pipe.fs, targets, frames, honor_use=prefs.honor_use)
        names = [t for t, _ in selection]
        if prefs.sep_sky_exp:
            pipe.status("fire_pipe: Matching science exposures with sky exposures...")
            flag = match_skies(pipe.fs, targets=names, no_tell_matches=True, reset=prefs.reset_sky_matches,
                               matcher=pipe.cb.match_skies, auto=prefs.auto_match_skies, fitsname=pipe.fitsname)
            if flag != 0:
                pipe.siren("fire_pipe: ERROR! Unable to match sky exposures! Exiting!")
                return result
        log.info("fire_pipe: Starting Reduction loop (parallel, %d workers)", prefs.nworkers)
        pipe.status(f"fire_pipe:  Will run pipeline on {len(names)} object{'s' if len(names) != 1 else ''}:")
        for t in names:
            pipe.status("    " + t)
        todo = []
        for itarg, (target, idx) in enumerate(selection):
            if not idx:
                log.warning("No frames found for this target (%s)", target)
            for iframe, i in enumerate(idx):
                todo.append((i, f"  Analyzing exposure {pipe.fs[i].fitsfile} (file {iframe + 1} of {len(idx)} for "
                                f"object {itarg + 1} of {len(names)})"))
        if pipe.cb.progress is not None:
            for i, _ in todo:
                pipe.cb.progress(fitnum(pipe.fs[i].fitsfile), PROGRESS_QUEUED, 0.0)
        if not todo:
            return result
        pipe.status(f"fire_pipe: building shared wavelength solutions for {len(todo)} frame(s)...")
        with use_row_cuts(prefs.row_cuts):
            prebuilt = prebuild_shared_arcs(pipe, [pipe.fs[i] for i, _ in todo])
        prebuilt = {**pipe.prebuilt_arcs, **prebuilt}
        tasks = deque(FrameTask(k, i, pipe.fs[i].copy(), str(pipe.reduxdir),
                                None if pipe.rawdir is None else str(pipe.rawdir), prefs, prebuilt, label,
                                pipe.nod_candidates(pipe.fs[i]) if prefs.nod_orders else None)
                      for k, (i, label) in enumerate(todo))
        if self.executor is None:
            self.executor = RayExecutor(prefs, done=pipe.tellsdone)
        not_started: list[FrameTask] = []
        inflight: dict = {}
        nmax = max(1, int(prefs.nworkers))
        t0 = time.monotonic()
        try:
            while tasks or inflight:
                if self.cancel is not None and self.cancel():
                    self._cancelled = True
                    not_started = list(tasks)
                    tasks.clear()
                    self._stop(inflight)
                    break
                while tasks and len(inflight) < nmax:
                    task = tasks.popleft()
                    log.info(task.label)
                    inflight[self.executor.submit(task)] = task
                ready = self.executor.wait(list(inflight), POLL)
                self._drain()
                for h in ready:
                    self._apply(self._collect(h, inflight.pop(h)))
            self._drain()
        finally:
            if hasattr(self.executor, "close"):
                self.executor.close()
        for task in not_started:
            if pipe.cb.progress is not None:
                pipe.cb.progress(fitnum(task.record.fitsfile), "cancelled", 0.0)
        for k in sorted(self.outcomes):
            result.exposures.extend(self.outcomes[k].exposures)
        result.cancelled = self._cancelled
        finished = [o.frame for k, o in sorted(self.outcomes.items()) if o.science is not None]
        unfinished = [o.frame for k, o in sorted(self.outcomes.items()) if o.science is None] + \
            [fitnum(t.record.fitsfile) for t in not_started]
        log.info("fire_pipe: parallel run %s after %.1f s: %d frame(s) finished%s", "CANCELLED" if self._cancelled
                 else "done", time.monotonic() - t0, len(finished),
                 (f" ({', '.join(finished)}); not finished: {', '.join(unfinished) or 'none'}"
                  if self._cancelled else ""))
        return result

    def _stop(self, inflight: dict) -> None:
        """Cancel: stop flag, cancel tasks not started, wait ``grace`` s, then force-cancel."""
        ex = self.executor
        log.warning("fire_pipe: cancelling the parallel run (%d task(s) running)...", len(inflight))
        try:
            ex.request_stop()
        except Exception:          # noqa: BLE001
            log.debug("could not set the stop flag", exc_info=True)
        self._drain()
        for h, task in list(inflight.items()):
            if fitnum(task.record.fitsfile) not in self.started:
                ex.cancel(h, force=False)
        deadline = time.monotonic() + self.grace
        while inflight and time.monotonic() < deadline:
            ready = ex.wait(list(inflight), POLL)
            self._drain()
            for h in ready:
                self._apply(self._collect(h, inflight.pop(h)))
        for h, task in list(inflight.items()):
            log.warning("fire_pipe: %s did not stop within %.0f s; force-cancelling it", task.record.fitsfile,
                        self.grace)
            ex.cancel(h, force=True)
            inflight.pop(h)
            self._apply(FrameOutcome(task.order, task.index, fitnum(task.record.fitsfile), stopped=True,
                                     error="force-cancelled"))


def run_parallel(pipe: FirePipe, targets: Sequence[str] | None = None, frames: Sequence[str | int] | None = None,
                 cancel: Callable[[], bool] | None = None, executor=None,
                 grace: float = CANCEL_GRACE) -> PipelineResult:
    """Reduce the selected science frames (+ tellurics) of ``pipe.fs`` in parallel; see the module docstring."""
    return ParallelRun(pipe, cancel=cancel, executor=executor, grace=grace).run(targets=targets, frames=frames)


def run_pipeline(pipe: FirePipe, targets: Sequence[str] | None = None, frames: Sequence[str | int] | None = None,
                 cancel: Callable[[], bool] | None = None) -> PipelineResult:
    """:meth:`FirePipe.run` (serial, ``prefs.parallel = False``) or :func:`run_parallel`.

    Falls back to the serial loop, with a message, if Ray is not installed or the preferences ask for
    interactive checks. ``cancel``: polled by the parallel coordinator (the serial loop is cancelled
    through its callbacks, as before).
    """
    p = pipe.prefs
    if not p.parallel:
        return pipe.run(targets=targets, frames=frames)
    blockers = parallel_blockers(p)
    if blockers:
        pipe.siren(f"Parallel processing is not available with {', '.join(blockers)} (Preferences); running "
                   "serially.", logging.WARNING)
        return pipe.run(targets=targets, frames=frames)
    if import_ray() is None:
        pipe.siren(RAY_MISSING, logging.WARNING)
        return pipe.run(targets=targets, frames=frames)
    return run_parallel(pipe, targets=targets, frames=frames, cancel=cancel)


__all__ = ["run_pipeline", "run_parallel", "ParallelRun", "RayExecutor", "RunControl", "FrameTask", "FrameOutcome",
           "reduce_frame_task", "parallel_blockers", "init_ray", "shutdown_ray", "import_ray", "ray_available",
           "TaskStopped", "record_updates", "apply_updates"]
