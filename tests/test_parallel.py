"""Parallel reduction (Ray) with fake pipeline stages: struct updates, telluric dedupe, shared
calibrations, cancel, progress events, fallback without Ray, prefs/CLI plumbing.

Most tests run the coordinator with an in-process executor (same task function as a Ray worker);
the ``ray`` tests start a small local Ray (2 CPUs) whose workers install the same fakes.
"""
from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import parallel_fakes as PF
import pytest

from firehose_pyro import cli
from firehose_pyro.echelle import parallel as PAR
from firehose_pyro.echelle import pipeline as P
from firehose_pyro.io.firestrct import FireStruct


class InlineExecutor:
    """Runs each submitted task in-process, one per ``wait`` call (deterministic test double of
    :class:`~firehose_pyro.echelle.parallel.RayExecutor`)."""

    def __init__(self, done=()):
        self.control = PAR.RunControl(done)
        self.tasks, self.results, self.order = {}, {}, []
        self.cancelled: dict[int, bool] = {}
        self.closed = False

    def submit(self, task):
        h = len(self.order)
        self.order.append(h)
        self.tasks[h] = task
        return h

    def wait(self, handles, timeout):
        for h in handles:
            if h not in self.results:
                if h in self.cancelled:
                    self.results[h] = None
                else:
                    self.results[h] = PAR.reduce_frame_task(self.tasks[h], PAR.LocalTaskControl(self.control))
                return [h]
        return []

    def result(self, h):
        if self.results.get(h) is None:
            raise RuntimeError("TaskCancelledError")
        return self.results[h]

    def cancel(self, h, force=False):
        self.cancelled[h] = force

    def request_stop(self):
        self.control.request_stop()

    def drain(self):
        return self.control.drain()

    def close(self):
        self.closed = True


@pytest.fixture
def fakes(monkeypatch):
    PF.install(monkeypatch.setattr)
    monkeypatch.setattr(PF, "ON_EXTRACT", None)
    return PF


def _recs():
    # 30: OH; 31 and 32: ThAr arc 0010 (shared); 30 and 31 share tellurics 0020/0021 (arc 0022, shared);
    # 32: telluric 0023 with its own arc 0024
    return [PF.sci(30, oh=1), PF.sci(31, oh=0), PF.sci(32, oh=0, tfiles="0023", tarcs="0024")]


def _run(tmp_path, name, parallel, recs=None, executor=None, cancel=None, **prefs):
    d = PF.make_dirs(tmp_path / name)
    fs = FireStruct(recs or _recs())
    events = []
    sirens = []
    cb = P.PipelineCallbacks(progress=lambda f, s, x: events.append((f, s, x)), siren=sirens.append)
    pipe = P.FirePipe(fs, d.red, rawdir=d.raw, prefs=P.PipelinePrefs(nworkers=2, **prefs), callbacks=cb)
    if parallel:
        res = PAR.run_parallel(pipe, executor=executor or InlineExecutor(), cancel=cancel, grace=5.0)
    else:
        res = pipe.run()
    return fs, res, d, events, sirens


def _key(res):
    return [(e.frame, e.kind, e.status, e.science) for e in res.exposures]


def _states(fs):
    return [PAR.record_state(r) for r in fs]


def _relative(lines):
    return Counter(ln.split(" pid=")[0] for ln in lines)


# ---------------------------------------------------------------- building blocks
def test_run_control_claims_and_stop():
    c = PAR.RunControl(done=["t0"])
    assert not c.claim("t0", "a")                       # finished in an earlier run
    assert c.claim("t1", "a") and not c.claim("t1", "b")    # one task at a time
    c.release("t1", done=False)                         # attempt did not finish: free again
    assert c.claim("t1", "b")
    c.release("t1", done=True)
    assert not c.claim("t1", "c") and c.done() == ["t0", "t1"]
    c.push([("progress", "1", "x", 0.5)])
    assert c.drain() == [("progress", "1", "x", 0.5)] and c.drain() == []
    assert not c.stop_requested()
    c.request_stop()
    assert c.stop_requested()


def test_record_updates_roundtrip():
    rec = PF.sci(30)
    before = PAR.record_state(rec)
    work = rec.copy()
    work.get("objstrfile")
    work.get("echextfile")
    up = PAR.record_updates(before, work)
    assert up == {"objstrfile": "Object/Obj_0030.fits", "echextfile": "Final/f0030.fits"}
    PAR.apply_updates(rec, up)
    assert PAR.record_state(rec) == PAR.record_state(work)


def test_parallel_blockers():
    assert PAR.parallel_blockers(P.PipelinePrefs()) == []
    assert PAR.parallel_blockers(P.PipelinePrefs(chkobj=4)) == []        # reference star: not interactive
    assert len(PAR.parallel_blockers(P.PipelinePrefs(chkobj=1, chkwpix=1, chkext=1))) == 3


# ---------------------------------------------------------------- equivalence with the serial loop
@pytest.mark.parametrize("clobber", [False, True])
def test_parallel_matches_serial(tmp_path, fakes, clobber):
    fs_s, res_s, d_s, _, _ = _run(tmp_path, "serial", False, clobber=clobber)
    fs_p, res_p, d_p, _, _ = _run(tmp_path, "parallel", True, clobber=clobber)
    assert _key(res_p) == _key(res_s)
    assert ("0020", "telluric", "done", "0030") in _key(res_p)
    assert [k for k in _key(res_p) if k[0] in ("0020", "0021")] == [("0020", "telluric", "done", "0030"),
                                                                     ("0021", "telluric", "done", "0030")]
    assert _states(fs_p) == _states(fs_s)                 # struct updates applied by the coordinator
    assert fs_p[0].objstrfile == "Object/Obj_0030.fits" and fs_p[2].objstrfile == "Object/Obj_0032.fits"
    objs_s = [c for c in PF.calls(d_s.red) if c.startswith("obj")]
    objs_p = [c for c in PF.calls(d_p.red) if c.startswith("obj")]
    assert _relative(objs_p) == _relative(objs_s)         # each telluric extracted once
    assert len(objs_p) == 6                               # 3 science + 0020, 0021, 0023
    arcs_s = Counter(c for c in PF.calls(d_s.red) if c.startswith("arc"))
    arcs_p = Counter(c for c in PF.calls(d_p.red) if c.startswith("arc"))
    if not clobber:
        assert arcs_p == arcs_s
    else:
        # documented deviation: with clobber, shared solutions are built once (serial: per user)
        assert arcs_s["arc 0010 ThAr fire_0031.fits"] == 1 and arcs_s["arc 0010 ThAr fire_0032.fits"] == 1
        assert arcs_p["arc 0010 ThAr fire_0031.fits"] == 1 and arcs_p["arc 0010 ThAr fire_0032.fits"] == 0
        assert arcs_s["arc 0022 ThAr -"] == 2 and arcs_p["arc 0022 ThAr -"] == 1
        assert arcs_p["arc 0030 OH -"] == 1 and arcs_p["arc 0024 ThAr -"] == 1


def test_shared_arcs_are_prebuilt_by_coordinator(tmp_path, fakes):
    d = PF.make_dirs(tmp_path)
    fs = FireStruct(_recs())
    pipe = P.FirePipe(fs, d.red, rawdir=d.raw)
    pre = P.prebuild_shared_arcs(pipe, list(fs))
    names = sorted(Path(k).name for k in pre)
    assert names == ["ArcImg0010.fits.gz", "ArcImg0022.fits.gz"] and all(v is None for v in pre.values())
    # in the order the serial loop first needs them: 0030's tellurics, then 0031's ThAr arc
    assert PF.calls(d.red) == ["arc 0022 ThAr -", "arc 0010 ThAr fire_0031.fits"]


def test_shared_arc_failure_skips_every_user(tmp_path, fakes, monkeypatch):
    def boom(job, *a, **k):
        if job.name == "0010":
            raise P.SkipExposure("arc 0010 is broken")
        return PF.fake_run_arc(job, *a, **k)
    monkeypatch.setattr(P.C, "run_arc", boom)
    _, res, _, _, _ = _run(tmp_path, "p", True)
    sci = {e.frame: (e.status, e.message) for e in res.exposures if e.kind == "science"}
    assert sci["0030"][0] == "done"
    assert sci["0031"][0] == sci["0032"][0] == "skipped" and "broken" in sci["0032"][1]


def test_failed_science_skips_its_tellurics_others_reduce_them(tmp_path, fakes, monkeypatch):
    def findobj(img, ivar, wave, tset, std=False, **kw):
        return None if "fire_0030" in kw.get("title", "") else PF.fake_findobj(img, ivar, wave, tset, std, **kw)
    monkeypatch.setattr(P.FO, "fire_findobj", findobj)
    _, res_s, _, _, _ = _run(tmp_path, "s", False)
    _, res_p, _, _, _ = _run(tmp_path, "p", True)
    assert _key(res_p) == _key(res_s)
    assert ("0030", "science", "skipped", None) in _key(res_p)
    assert ("0020", "telluric", "done", "0031") in _key(res_p)      # reduced by the next frame that needs it


def test_task_returns_updates_and_never_touches_coordinator_record(tmp_path, fakes):
    d = PF.make_dirs(tmp_path)
    rec = PF.sci(30, tfiles="")
    task = PAR.FrameTask(0, 0, rec.copy(), str(d.red), str(d.raw), P.PipelinePrefs())
    out = PAR.reduce_frame_task(task, PAR.LocalTaskControl(PAR.RunControl()))
    assert rec.objstrfile == "" and out.status == "done" and not out.stopped
    assert out.updates["objstrfile"] == "Object/Obj_0030.fits"
    assert out.updates["arcimgfits"] == "Arcs/ArcImg0030.fits.gz"
    assert out.science.products["obj"] == d.red / "Object/Obj_0030.fits"


# ---------------------------------------------------------------- progress
def test_progress_events_serial_and_parallel(tmp_path, fakes):
    for name, par in (("s", False), ("p", True)):
        _, _, _, ev, _ = _run(tmp_path, name, par)
        frames = ["0030", "0031", "0032"]
        assert [f for f, s, _ in ev if s == P.PROGRESS_QUEUED] == frames
        final = {f: s for f, s, _ in ev if s in P.PROGRESS_FINAL}
        assert final == {f: "done" for f in frames}
        steps = [s for f, s, _ in ev if f == "0030"]
        for want in ("wavelength calibration", "sky model", "object finding", "extraction order 4 of 4",
                     "telluric 0020: extraction order 2 of 4", "telluric 0021: sky model"):
            assert want in steps, (name, want)
        fr = [x for f, s, x in ev if f == "0030" and s not in P.PROGRESS_FINAL and s != P.PROGRESS_QUEUED]
        assert fr == sorted(fr) and 0.0 <= fr[0] and fr[-1] <= 1.0      # monotonic within a frame
        sci_end = max(x for f, s, x in ev if f == "0030" and s.startswith("extraction order"))
        assert sci_end == pytest.approx(P.SCIENCE_SHARE)


def test_progress_model_and_throttled_panel(qapp_or_skip):
    from firehose_pyro.gui.progress_panel import ExtractProgressPanel, ProgressModel
    m = ProgressModel()
    for f in ("2046", "2047", "2048"):
        m.update(f, P.PROGRESS_QUEUED, 0.0)
    m.update("2046", P.PROGRESS_START, 0.0)
    m.update("2046", "extraction order 7 of 21", 0.5)
    m.update("2047", "sky model", 0.2)
    total, counts, running = m.snapshot()
    assert total == 3 and counts["done"] == 0 and [r.frame for r in running] == ["2046", "2047"]
    finished = []
    panel = ExtractProgressPanel(m, on_frame_finished=lambda: finished.append(1))
    panel.refresh()
    assert panel.overall.maximum() == 3 and panel.overall.value() == 0
    m.update("2046", "done", 1.0)
    m.update("2047", "failed", 1.0)
    m.update("2046", "done", 1.0)                         # repeated final: counted once
    m.update("2046", "extraction order 21 of 21", 0.7)    # late event after the final status: ignored
    panel.refresh()
    assert panel.overall.value() == 2 and "done 1" in panel.counts.text() and "failed 1" in panel.counts.text()
    assert finished == [1] and m.snapshot()[2] == []
    v = m.version
    panel.refresh()                                       # nothing changed: no redraw, no callback
    assert m.version == v and finished == [1]


@pytest.fixture
def qapp_or_skip():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------- cancel
def test_cancel_between_frames(tmp_path, fakes):
    finals = []
    d = PF.make_dirs(tmp_path)
    fs = FireStruct(_recs())
    cb = P.PipelineCallbacks(progress=lambda f, s, x: finals.append((f, s)) if s in P.PROGRESS_FINAL else None)
    pipe = P.FirePipe(fs, d.red, rawdir=d.raw, prefs=P.PipelinePrefs(nworkers=1), callbacks=cb)
    ex = InlineExecutor()
    res = PAR.run_parallel(pipe, executor=ex, cancel=lambda: len(finals) >= 1, grace=5.0)
    assert res.cancelled and ex.closed
    assert {e.frame for e in res.exposures if e.kind == "science"} == {"0030"}
    assert fs[0].objstrfile == "Object/Obj_0030.fits"
    assert fs[1].objstrfile == "" and fs[2].objstrfile == ""      # not started: nothing recorded
    assert ("0031", "cancelled") in finals and ("0032", "cancelled") in finals
    assert not (d.red / "Object/Obj_0031.fits").exists()


def test_stop_inside_running_task_records_nothing(tmp_path, fakes, monkeypatch):
    ex = InlineExecutor()
    n = {"sci": 0}

    def on_extract(kw):                                   # science frames and tellurics
        n["sci"] += 1
        if n["sci"] == 4:                                 # 0030, 0020, 0021, then 0031's science
            ex.control.request_stop()
    monkeypatch.setattr(PF, "ON_EXTRACT", on_extract)
    fs, res, d, ev, _ = _run(tmp_path, "p", True, executor=ex, cancel=ex.control.stop_requested)
    assert res.cancelled
    assert [k for k in _key(res) if k[1] == "science"] == [("0030", "science", "done", None)]
    assert fs[1].objstrfile == "" and fs[1].echextfile == ""      # stopped mid-extraction: no updates
    assert not (d.red / "Object/Obj_0031.fits").exists()          # stopped before writing
    final = {f: s for f, s, _ in ev if s in P.PROGRESS_FINAL}
    assert final == {"0030": "done", "0031": "cancelled", "0032": "cancelled"}


def test_stop_after_science_keeps_science(tmp_path, fakes, monkeypatch):
    """Stopped while reducing a telluric: the finished science frame is kept and recorded."""
    ex = InlineExecutor()
    n = {"k": 0}

    def on_extract(kw):
        n["k"] += 1
        if n["k"] == 2:                                   # 0030 science done; stop in telluric 0020
            ex.control.request_stop()
    monkeypatch.setattr(PF, "ON_EXTRACT", on_extract)
    fs, res, d, _, _ = _run(tmp_path, "p", True, executor=ex, cancel=ex.control.stop_requested)
    assert res.cancelled and _key(res) == [("0030", "science", "done", None)]
    assert fs[0].objstrfile == "Object/Obj_0030.fits"
    assert not (d.red / "Object/Obj_0020.fits").exists()


# ---------------------------------------------------------------- fallback and plumbing
def test_fallback_without_ray(tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(PAR, "import_ray", lambda: None)
    d = PF.make_dirs(tmp_path)
    fs = FireStruct(_recs())
    sirens = []
    pipe = P.FirePipe(fs, d.red, rawdir=d.raw, prefs=P.PipelinePrefs(parallel=True),
                      callbacks=P.PipelineCallbacks(siren=sirens.append))
    res = PAR.run_pipeline(pipe)
    assert any("Ray, which is not installed" in s for s in sirens)
    assert res.by_status("done") and not res.cancelled            # ran serially
    with pytest.raises(RuntimeError, match="not installed"):
        PAR.init_ray(2)


def test_interactive_prefs_run_serially(tmp_path, fakes, monkeypatch):
    called = []
    monkeypatch.setattr(PAR, "run_parallel", lambda *a, **k: called.append(1))
    d = PF.make_dirs(tmp_path)
    sirens = []
    pipe = P.FirePipe(FireStruct([PF.sci(30, tfiles="")]), d.red, rawdir=d.raw,
                      prefs=P.PipelinePrefs(parallel=True, chkwpix=1),
                      callbacks=P.PipelineCallbacks(siren=sirens.append))
    res = PAR.run_pipeline(pipe)
    assert not called and res.by_status("done") and "slit-tilt inspection" in sirens[0]


def test_prefs_defaults_and_toml(tmp_path):
    p = P.PipelinePrefs()
    assert p.parallel is False and p.ray_address is None
    assert p.nworkers == min(6, os.cpu_count() or 1)
    assert P.PipelinePrefs.idl2019().parallel is False
    f = tmp_path / "p.toml"
    f.write_text('[pipeline]\nparallel = true\nnworkers = 3\nray_address = "auto"\n')
    q = P.PipelinePrefs.from_toml(f)
    assert q.parallel and q.nworkers == 3 and q.ray_address == "auto"


def test_cli_parallel_options(tmp_path, fakes, monkeypatch):
    d = PF.make_dirs(tmp_path)
    FireStruct([PF.sci(30, tfiles="")]).write(str(tmp_path / "fs.fits"))
    seen = {}

    def fake_run_pipeline(pipe, targets=None, frames=None, cancel=None):
        seen["prefs"] = pipe.prefs
        return pipe.run(targets, frames)
    monkeypatch.setattr(PAR, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(PAR, "shutdown_ray", lambda: seen.setdefault("shutdown", True))
    args = [str(tmp_path / "fs.fits"), "--raw", str(d.raw), "--redux", str(d.red), "-q"]
    assert cli.main(args + ["--parallel", "--workers", "3", "--ray-address", "auto", "--idl2019"]) == 0
    assert seen["prefs"].parallel and seen["prefs"].nworkers == 3 and seen["prefs"].ray_address == "auto"
    assert seen["shutdown"] and not seen["prefs"].fix_idl_bugs
    seen.clear()
    assert cli.main(args) == 0 and "prefs" not in seen             # serial path: FirePipe.run directly
    assert cli.main(args + ["--parallel", "--workers", "0"]) == 2


def test_gui_prefs_dialog_parallel_frame(qapp_or_skip):
    from types import SimpleNamespace

    from firehose_pyro.gui.prefs_dialog import GuiPrefs, PrefsDialog
    owner = SimpleNamespace(base_prefs=P.PipelinePrefs(), live_extract_plots=True)
    d = PrefsDialog(GuiPrefs(), owner=owner)
    assert not d.parallel.isChecked() and d.nworkers.value() == P.default_nworkers()
    assert d.liveplots.isEnabled() and not d.nworkers.isEnabled()
    d.parallel.setChecked(True)
    d.nworkers.setValue(3)
    assert owner.base_prefs.parallel and owner.base_prefs.nworkers == 3
    assert not d.liveplots.isEnabled() and "serial runs only" in d.liveplots.toolTip()
    d.parallel.setChecked(False)
    assert d.liveplots.isEnabled() and not owner.base_prefs.parallel
    d.close()


# ---------------------------------------------------------------- real Ray (2 CPUs)
@pytest.fixture(scope="module")
def ray_local():
    ray = pytest.importorskip("ray")
    tests_dir = str(Path(__file__).resolve().parent)
    env = {"PYTHONPATH": os.pathsep.join([tests_dir, os.environ.get("PYTHONPATH", "")]),
           "FIREHOSE_FAKE_EXT_SLEEP": "0.05", "FIREHOSE_SLEEP_GUARD": "0"}
    if ray.is_initialized():
        ray.shutdown()
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False,
             runtime_env={"env_vars": env, "worker_process_setup_hook": "parallel_fakes.install"})
    yield ray
    ray.shutdown()
    PAR._RAY_CONFIG = None


def test_ray_run_matches_serial(tmp_path, fakes, ray_local):
    fs_s, res_s, d_s, _, _ = _run(tmp_path, "serial", False)
    d = PF.make_dirs(tmp_path / "ray")
    fs = FireStruct(_recs())
    events = []
    pipe = P.FirePipe(fs, d.red, rawdir=d.raw, prefs=P.PipelinePrefs(parallel=True, nworkers=2),
                      callbacks=P.PipelineCallbacks(progress=lambda f, s, x: events.append((f, s))))
    res = PAR.run_pipeline(pipe)
    assert _key(res) == _key(res_s) and _states(fs) == _states(fs_s)
    objs = [c for c in PF.calls(d.red) if c.startswith("obj")]
    assert _relative(objs) == _relative([c for c in PF.calls(d_s.red) if c.startswith("obj")])
    assert all(f"pid={os.getpid()}" not in c for c in objs)        # extracted in Ray workers
    assert ("0031", "extraction order 2 of 4") in events and ("0032", "done") in events


def test_ray_cancel(tmp_path, fakes, ray_local):
    d = PF.make_dirs(tmp_path)
    fs = FireStruct([PF.sci(n, oh=1, tfiles="") for n in (30, 31, 32, 33)])
    events = []
    pipe = P.FirePipe(fs, d.red, rawdir=d.raw, prefs=P.PipelinePrefs(parallel=True, nworkers=2),
                      callbacks=P.PipelineCallbacks(progress=lambda f, s, x: events.append((f, s))))
    t0 = time.monotonic()
    res = PAR.run_parallel(pipe, cancel=lambda: any(s.startswith("extraction order 1") for _, s in events), grace=30)
    assert res.cancelled and time.monotonic() - t0 < 30
    done = {e.frame for e in res.exposures if e.status == "done"}
    for i, n in enumerate(("0030", "0031", "0032", "0033")):
        recorded = fs[i].objstrfile != ""
        assert recorded == (n in done)                               # only finished frames recorded
        assert (d.red / f"Object/Obj_{n}.fits").exists() == (n in done)
    assert ("0032", "cancelled") in events and ("0033", "cancelled") in events


def test_init_ray_limits_worker_threads(monkeypatch):
    """Local and cluster Ray: N workers use N cores (BLAS/OpenMP single-threaded in each worker)."""
    from types import SimpleNamespace
    calls = []
    fake = SimpleNamespace(is_initialized=lambda: False, init=lambda **kw: calls.append(kw), shutdown=lambda: None)
    monkeypatch.setattr(PAR, "import_ray", lambda: fake)
    monkeypatch.setattr(PAR, "_RAY_CONFIG", None)
    PAR.init_ray(3)
    PAR._RAY_CONFIG = None
    PAR.init_ray(3, address="auto")
    PAR._RAY_CONFIG = None
    assert calls[0]["num_cpus"] == 3 and calls[1]["address"] == "auto"
    for kw in calls:
        env = kw["runtime_env"]["env_vars"]
        assert all(env[k] == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"))
