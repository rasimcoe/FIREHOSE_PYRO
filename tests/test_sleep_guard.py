"""SleepGuard: idle-sleep assertion only during extraction, on AC power, lid open (PUNCHLIST F5)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication  # noqa: E402

from firehose_pyro.gui import sleep_guard as SG  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeProc:
    def __init__(self, cmd):
        self.cmd, self.terminated = cmd, False

    def terminate(self):
        self.terminated = True


def _guard(state):
    procs = []

    def spawn(cmd):
        procs.append(FakeProc(cmd))
        return procs[-1]
    g = SG.SleepGuard(power=lambda: state["ac"], lid=lambda: state["open"], spawn=spawn, enabled=True)
    return g, procs


def test_holds_only_during_extraction_on_ac_with_lid_open(app):
    state = {"ac": True, "open": True}
    g, procs = _guard(state)
    g.job_started("fire_makeflat")                      # not an extraction: nothing
    assert not g.holding and not procs
    g.job_started("fire_pipe")
    assert g.holding and procs[0].cmd[:2] == ["caffeinate", "-i"] and procs[0].cmd[-1] == str(os.getpid())
    state["ac"] = False                                 # unplugged: released at the next poll
    g.check()
    assert not g.holding and procs[0].terminated
    state["ac"] = True
    g.check()
    assert g.holding and len(procs) == 2
    state["open"] = False                               # lid closed: released
    g.check()
    assert not g.holding and procs[1].terminated
    state["open"] = True
    g.check()
    assert g.holding
    g.job_finished()                                    # job done: released, polling stops
    assert not g.holding and procs[2].terminated and not g.timer.isActive()
    g.check()
    assert not g.holding                                # no job: never holds


def test_not_started_on_battery_or_when_disabled(app):
    state = {"ac": False, "open": True}
    g, procs = _guard(state)
    g.job_started("fire_pipe")
    assert not g.holding and g.timer.isActive()
    g.job_finished()
    g2 = SG.SleepGuard(power=lambda: True, lid=lambda: True, spawn=FakeProc, enabled=False)
    g2.job_started("fire_pipe")
    assert not g2.holding


def test_parsers(monkeypatch):
    monkeypatch.setattr(SG, "_run", lambda cmd: "Now drawing from 'AC Power'\n -InternalBattery-0 100%")
    assert SG.on_ac_power()
    monkeypatch.setattr(SG, "_run", lambda cmd: "Now drawing from 'Battery Power'\n")
    assert not SG.on_ac_power()
    monkeypatch.setattr(SG, "_run", lambda cmd: '  |   "AppleClamshellState" = Yes\n')
    assert not SG.lid_open()
    monkeypatch.setattr(SG, "_run", lambda cmd: '  |   "AppleClamshellState" = No\n')
    assert SG.lid_open()
    monkeypatch.setattr(SG, "_run", lambda cmd: "")
    assert SG.lid_open() and not SG.on_ac_power()


def test_env_switch_and_spawn_failure(app, monkeypatch):
    monkeypatch.setenv("FIREHOSE_SLEEP_GUARD", "0")
    assert not SG.supported()

    def broken(cmd):
        raise OSError("no caffeinate")
    g = SG.SleepGuard(power=lambda: True, lid=lambda: True, spawn=broken, enabled=True)
    g.job_started("fire_pipe")                          # must not raise
    assert not g.holding and not g.enabled and not g.timer.isActive()


def test_main_window_wires_guard(app, tmp_path):
    from firehose_pyro.gui import main_window as MW
    w = MW.FirehoseWindow(rawdir=str(tmp_path) + "/", reduxdir=str(tmp_path) + "/")
    seen = []
    w.sleep_guard.job_started = lambda name: seen.append(("start", name))
    w.sleep_guard.job_finished = lambda: seen.append(("stop",))
    w.run_job("fire_pipe", lambda token: 1)
    w.jobs.wait(5000)
    for _ in range(50):
        app.processEvents()
        if ("stop",) in seen:
            break
    assert seen[0] == ("start", "fire_pipe") and ("stop",) in seen
    w.close()
