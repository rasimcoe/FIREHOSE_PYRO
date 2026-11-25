"""ds9/XPA display layer and the interactive aperture / slit-edge tools, without ds9.

Pure tests of command strings, region text and parsing, program discovery; the XPA backend
with a fake runner; the IDL ``xatv`` adapters on the headless backend; the aperture and edge
helpers; offscreen Qt tests of both dialogs and of the main-window hooks. Real-ds9 tests are in
``test_ds9_real.py``.
"""
from __future__ import annotations

import os
import stat
import subprocess

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from firehose_pyro.gui import aperture_tool as A  # noqa: E402
from firehose_pyro.gui import display as D  # noqa: E402
from firehose_pyro.gui import edge_editor as E  # noqa: E402


# ----------------------------------------------------------------- program discovery
def _fake_tools(d, names=D.XPA_TOOLS):
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        p = d / n
        p.write_text("#!/bin/sh\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return d


def test_find_xpa_tools_order(tmp_path, monkeypatch):
    cfg = _fake_tools(tmp_path / "cfg")
    env = _fake_tools(tmp_path / "env")
    path = _fake_tools(tmp_path / "path")
    monkeypatch.setenv("PATH", str(path))
    monkeypatch.setenv(D.XPA_DIR_ENV, str(env))
    assert D.find_xpa_tools(str(cfg))["xpaset"] == str(cfg / "xpaset")       # explicit config first
    assert D.find_xpa_tools()["xpaget"] == str(env / "xpaget")              # then $FIREHOSE_XPA_DIR
    monkeypatch.delenv(D.XPA_DIR_ENV)
    assert D.find_xpa_tools()["xpaaccess"] == str(path / "xpaaccess")       # then PATH
    dirs = D.xpa_search_dirs()
    assert dirs.index("<PATH>") < dirs.index(os.path.join(__import__("sys").prefix, "bin"))
    assert dirs.index("/opt/homebrew/bin") > dirs.index("<PATH>")


def test_find_xpa_tools_needs_all_three(tmp_path, monkeypatch):
    part = _fake_tools(tmp_path / "part", names=("xpaset", "xpaget"))
    monkeypatch.setattr(D, "XPA_FALLBACK_DIRS", ())
    monkeypatch.setattr(D, "XPA_FALLBACK_GLOBS", ())
    monkeypatch.setattr(D.sys, "prefix", str(tmp_path / "nothing"))
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("PATH", str(part))
    monkeypatch.delenv(D.XPA_DIR_ENV, raising=False)
    assert D.find_xpa_tools(str(part)) is None


def test_find_ds9(tmp_path, monkeypatch):
    exe = tmp_path / "myds9"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv(D.DS9_ENV, str(exe))
    assert D.find_ds9() == str(exe)
    monkeypatch.delenv(D.DS9_ENV)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(D, "DS9_FALLBACKS", (str(exe),))
    assert D.find_ds9() == str(exe)                                         # app-bundle style fallback
    assert D.find_ds9(str(exe)) == str(exe)


# ----------------------------------------------------------------- command strings
def test_commands_and_constants():
    assert D.LOAD_CMD == "file" and D.DS9_TARGET == "firehose" and D.XPA_ENV == {"XPA_METHOD": "local"}
    assert D.ds9_launch_cmd("/x/ds9") == ["/x/ds9", "-title", "firehose"]
    assert D.xpa_access_cmd("firehose") == ["xpaaccess", "firehose"]
    assert D.scale_args((-6, 6), "histequ") == [["scale", "histequ"], ["scale", "limits", "-6", "6"]]


# ----------------------------------------------------------------- region text
def test_segment_and_edges_are_one_based():
    t = D.segment_line([0.0, 9.0], [0.0, 99.0], color="red", tag="left", text="L")
    assert t == "segment(1.00,1.00,10.00,100.00) # color=red text={L} tag={left}"
    left = np.full((2, 100), 10.0)
    right = np.full((2, 100), 20.0)
    txt = D.edge_regions(left, right, orders=[31, 30], step=50)
    lines = txt.splitlines()
    assert lines[0] == D.REGION_HEADER and lines[2] == "image"
    assert sum(ln.startswith("segment(") for ln in lines) == 4
    assert "segment(11.00,1.00,11.00,51.00,11.00,100.00) # color=green tag={left}" in lines
    assert any(ln.startswith("# text(16.00,") and "text={31}" in ln for ln in lines)
    # (ny, n) input is transposed
    assert D.edge_regions(left.T, right.T, step=50) == D.edge_regions(left, right, step=50)


def test_trace_tilt_seed_regions():
    tr = np.full((2, 50), 30.0)
    t = D.trace_regions(tr, np.array([[3.0, 4.0], [3.0, 4.0]]), labels=["a31", "a30"], step=25)
    assert t.count("tag={trace}") == 2 and t.count("tag={aperture}") == 4 and "dash=1" in t
    assert "segment(28.00,1.00,28.00,26.00,28.00,50.00)" in t       # 30 - 3 + 1
    assert "segment(35.00,1.00" in t                                 # 30 + 4 + 1
    assert D.trace_regions(tr, np.zeros((2, 2))).count("aperture") == 0   # optimal extraction: APER = 0
    xfit = np.array([[10.0, 50.0], [11.0, 51.0], [12.0, 52.0]])
    tt = D.tilt_regions(xfit, xpos=xfit)
    assert tt.count("segment(") == 2 and "segment(11.00,1.00,12.00,2.00,13.00,3.00)" in tt and "point=x" in tt
    s = D.seed_regions([100.0], [180.0], row=1255.0, halfheight=10)
    assert "line(101.00,1246.00,101.00,1266.00) # line=0 0 color=green width=2 tag={left}" in s
    assert "tag={right}" in s
    m = D.merge_regions(s, D.point_regions([1], [2]))
    assert m.count(D.REGION_HEADER) == 1 and "point(2.00,3.00)" in m and m.count("line(") == 2


def test_objstr_regions():
    from firehose_pyro.echelle import objstruct as OS
    o = OS.empty(2)
    o["OBJ_ID"] = "a"
    o["ORDER"] = [0, 1]
    o["TRACE"][:, :100] = 40.0
    o["APER"] = 5.0
    t = D.objstr_regions(o, ny=100)
    assert "text={a31}" in t and "text={a30}" in t and t.count("tag={aperture}") == 4


def test_parse_regions_ds9_output():
    text = """# Region file format: DS9 version 4.1
global color=green dashlist=8 3 width=1 font="helvetica 10 normal roman" select=1 highlite=1 dash=0
image
# segment(100,10,120,500,130,1000) color=red text={L0} tag={edge}
point(500,1000) # point=x color=cyan tag={seed} tag={user}
line(600,10,600,2000) # line=0 0 color=yellow
circle(800.5,800,20)
# text(10,20) text={Hello world}
"""
    regs = D.parse_regions(text)
    assert [r.shape for r in regs] == ["segment", "point", "line", "circle", "text"]
    seg, pt, ln, ci, tx = regs
    assert seg.color == "red" and seg.text == "L0" and seg.tags == ["edge"]
    assert pt.tags == ["seed", "user"] and pt.center() == (499.0, 999.0) and pt.props["point"] == "x"
    assert ln.center() == (599.0, 1004.0) and ln.vertices().shape == (2, 2)
    assert ci.color == "green" and ci.center() == (799.5, 799.0)
    assert tx.text == "Hello world"
    assert D.parse_crosshair("1025 1025\n") == (1024.0, 1024.0)
    assert D.parse_imexam("k 101.5 20") == ("k", 100.5, 19.0)
    assert D.parse_imexam("") is None and D.parse_crosshair("") is None


# ----------------------------------------------------------------- XPA backend with a fake runner
class FakeRunner:
    def __init__(self, outputs=None):
        self.calls = []
        self.outputs = outputs or {}

    def __call__(self, cmd, input=None, **kw):
        self.calls.append((cmd, input, kw.get("env", {}).get("XPA_METHOD"), kw.get("timeout")))
        key = cmd[0].split("/")[-1]
        sub = cmd[3] if key == "xpaset" and cmd[1] == "-p" else (cmd[2] if len(cmd) > 2 else "")
        out = self.outputs.get((key, sub), self.outputs.get(key, ""))
        err = b"XPA$ERROR bad\n" if (key, sub) == ("xpaset", "bogus") else b""
        return subprocess.CompletedProcess(cmd, 0, stdout=out.encode(), stderr=err)


def test_xpa_display_commands(tmp_path):
    r = FakeRunner({"xpaaccess": "yes", ("xpaget", "regions"): "image\npoint(11,21) # point=x\n",
                    ("xpaget", "crosshair"): "5 6", ("xpaget", "imexam"): "a 3 4"})
    d = D.XPADisplay(runner=r, tmpdir=str(tmp_path), target="fh")
    d.show_file("/data/f3050.fits.gz", frame=2, limits=(0.9, 1.1))
    cmds = [c for c, *_ in r.calls]
    assert ["xpaset", "-p", "fh", "frame", "frameno", "2"] in cmds
    assert ["xpaset", "-p", "fh", "file", "/data/f3050.fits.gz"] in cmds
    assert ["xpaset", "-p", "fh", "zoom", "to", "fit"] in cmds
    assert ["xpaset", "-p", "fh", "scale", "limits", "0.9", "1.1"] in cmds
    regs = d.get_regions()
    assert r.calls[-1][0] == ["xpaget", "fh", "regions", "-format", "ds9", "-system", "image"]
    assert regs[0].center() == (10.0, 20.0)
    assert d.crosshair() == (4.0, 5.0)
    assert d.imexam(timeout=None) == ("a", 2.0, 3.0) and r.calls[-1][3] is None   # waits for the key
    d.set_mode("region")
    assert r.calls[-1][0] == ["xpaset", "-p", "fh", "mode", "region"]
    d.set("bogus")
    assert "XPA$ERROR" in d.last_error
    out = tmp_path / "x.png"
    d.save_png(str(out))
    assert r.calls[-1][0] == ["xpaset", "-p", "fh", "saveimage", "png", str(out)]
    d.exit()
    assert r.calls[-1][0] == ["xpaset", "-p", "fh", "exit"]


def test_xpa_display_tool_paths_and_temp_files(tmp_path):
    r = FakeRunner({"xpaaccess": "yes"})
    tools = {t: f"/opt/xpa/bin/{t}" for t in D.XPA_TOOLS}
    d = D.XPADisplay(runner=r, tools=tools, tmpdir=str(tmp_path))
    for _ in range(10):
        d.show_image(np.zeros((4, 5)))
    assert r.calls[0][0][0] == "/opt/xpa/bin/xpaaccess"
    assert all(c[0][0].startswith("/opt/xpa/bin/") for c in r.calls)
    assert len(list(tmp_path.glob("display_*.fits"))) == 8          # cyclic temp files


def test_xpa_display_not_running(tmp_path, monkeypatch):
    r = FakeRunner({"xpaaccess": "no"})
    d = D.XPADisplay(runner=r, tmpdir=str(tmp_path), auto_launch=False)
    d.show_image(np.zeros((3, 3)))
    assert [c[0][0] for c in r.calls] == ["xpaaccess"]               # nothing sent without a ds9

    def boom(*a, **k):
        raise FileNotFoundError("xpaaccess")
    assert not D.XPADisplay(runner=boom).available()


# ----------------------------------------------------------------- xatv adapters (headless)
def test_xatv_adapters_on_null_display():
    from firehose_pyro.echelle import objstruct as OS
    d = D.NullDisplay()
    img = np.zeros((100, 80))
    o = OS.empty(1)
    o["TRACE"][0, :100] = 20
    d.findobj_chk(img, o)
    assert d.log[0].info["limits"] == (-70.0, 70.0) and d.log[1].kind == "regions"
    d.log.clear()
    d.extract_chk(img, img, o)
    imgs = [s for s in d.log if s.kind == "image"]
    assert [s.info["limits"] for s in imgs] == [(-50.0, 200.0), (-6.0, 6.0)]
    assert [s.info["frame"] for s in imgs] == [1, 2]
    d.log.clear()
    assert not d.tilts_chk("first_peaks", islit=0, arc1d=np.zeros(5), peaks=np.zeros(1))
    assert d.tilts_chk("traces", islit=20, rect=np.zeros((60, 2048)), xpos=np.zeros((60, 3)), xfit=np.zeros((60, 3)))
    assert d.log[0].info["limits"] == (-100.0, 1000.0) and d.log[0].shape == (60, 2048)
    assert d.tilts_chk("traces", islit=3, rect=np.zeros((60, 10)), xfit=np.zeros((60, 1)))
    assert d.log[2].info["limits"] == (-100.0, 200.0)
    d.log.clear()
    left = np.tile(np.arange(21)[:, None] * 90.0 + 100, (1, 100))
    d.show_orders(img, left, left + 50)
    assert d.log[0].info["mode"] == "zscale" and "text={31}" in d.log[1].info["text"]


# ----------------------------------------------------------------- aperture helpers
def _slits(norders=21, ny=200, width=50.0, gap=40.0, x0=100.0):
    left = np.array([np.full(ny, x0 + i * (width + gap)) + 0.01 * np.arange(ny) for i in range(norders)])
    return left, left + width


def test_locate_and_fit_center():
    left, right = _slits()
    assert A.locate(125.0, 10.0, left, right) == (0, pytest.approx((125.0 - 100.1) / 50.0))
    assert A.locate(170.0, 10.0, left, right) is None                     # in the gap
    assert np.all(A.fit_center([], default=0.99) == 0.95)
    one = A.fit_center([A.Mark(3, 0.4)])
    assert np.allclose(one, 0.4)
    two = A.fit_center([A.Mark(3, 0.4), A.Mark(10, 0.6)])
    assert np.allclose(two, 0.5)                                          # IDL: mean of two
    lin = A.fit_center([A.Mark(0, 0.3), A.Mark(10, 0.5), A.Mark(20, 0.7)])
    assert lin[5] == pytest.approx(0.4) and lin[20] == pytest.approx(0.7)
    quad = A.fit_center([A.Mark(k, 0.3 + 0.0005 * k * k) for k in (0, 5, 10, 20)], how="auto")
    assert quad[15] == pytest.approx(0.3 + 0.0005 * 225)


def test_aperture_radius_units():
    np.testing.assert_allclose(A.aperture_radius(10), 10.0)
    assert np.all(A.aperture_radius(50) == 30.0) and np.all(A.aperture_radius(0.2) == 1.0)
    arc = A.aperture_radius(1.0, "arcsec")
    assert arc[0] == pytest.approx(1.0 / 2.35 * 2 / (6.0 / 78.1745))     # xatv_xy_setaps_event
    assert arc.shape == (21,) and arc[0] > arc[-1]


def test_smash_profile_and_fit():
    left, right = _slits(norders=2, ny=100)
    img = np.zeros((100, 400))
    cols = np.arange(400)
    for r in range(100):
        c = left[1, r] + 0.3 * 50
        img[r] = np.exp(-0.5 * ((cols - c) / 2.0) ** 2)
    x, p = A.smash_profile(img, left, right, 1)
    assert x.size == 50 and abs(x[np.argmax(p)] - 0.3) < 0.03
    assert abs(np.abs(p).sum()) > 0
    f = A.ProfileFit(x, p, 0.05)
    xx = np.linspace(0, 1, 201)
    assert abs(xx[np.argmax(f(xx))] - 0.3) < 0.03
    assert f(np.array([-0.1, 1.2])).tolist() == [0.0, 0.0] and f(xx).dtype == np.float32


def test_marks_from_regions_and_answer():
    left, right = _slits()
    regs = D.parse_regions("image\npoint(126,11) # point=x\ncircle(171,11,5)\n"
                           "line(101,1,101,50) # tag={left}\n# text(126,11) text={x}\n")
    marks, outside = A.marks_from_regions(regs, left, right)
    assert len(marks) == 1 and outside == 1 and marks[0].order == 31
    ans = A.boxcar_answer(np.full(21, 0.5), np.full(21, 4.0), left, right)
    assert ans["xx"].shape == left.shape and ans["yy"].shape == (left.shape[1],)
    np.testing.assert_allclose(ans["xx"], left + 25.0)


def test_findobj_accepts_tool_answer_and_none(monkeypatch):
    """The tool's answer drives fire_findobj; None falls back to the automated finder."""
    from test_findobj import _image, _tset

    from firehose_pyro.echelle import findobj as F
    monkeypatch.setattr(F, "fire_ordermask",
                        lambda tset, fsr=False, **kw: np.where(F.slits2mask(tset) > 0, 32 - F.slits2mask(tset), 0))
    ts = _tset()
    img, truth = _image(ts)
    left, right = A.edges_of(ts)
    frac = A.fit_center([A.Mark(5, 0.3)])
    res = F.fire_findobj(img, np.ones_like(img), img + 1e4, ts, archive_shift=(44, 0),
                         inter=lambda *a: A.boxcar_answer(frac, A.aperture_radius(4.0), left, right))
    assert np.max(np.abs(res.objstr["TRACE"] - truth)) < 1e-3 and np.all(res.objstr["APER"] == 4.0)
    auto = F.fire_findobj(img, np.ones_like(img), img + 1e4, ts, archive_shift=(44, 0), nfind=1,
                          inter=lambda *a: None)
    assert auto.info is not None and np.max(np.abs(auto.objstr["TRACE"] - truth)) < 0.05


# ----------------------------------------------------------------- edge helpers
def _fsum():
    x = np.arange(600.0)
    f = np.zeros_like(x)
    for c in (150, 300, 450):
        f += 100 * np.exp(-0.5 * ((x - c) / 3) ** 2) - 100 * np.exp(-0.5 * ((x - c - 60) / 3) ** 2)
    return f


def test_edge_helpers():
    f = _fsum()
    assert E.snap(f, 153.0, "left") == 150.0 and E.snap(f, 208.0, "right") == 210.0
    assert E.classify(f, 150) == "left" and E.classify(f, 210) == "right"
    assert E.validate(np.array([150.0, 300.0, 450.0]), norders=3) == ""
    assert "2 found, 3 expected" in E.validate(np.array([150.0, 300.0]), norders=3)
    assert "apart" in E.validate(np.array([150.0, 170.0, 450.0]), norders=3)
    regs = D.parse_regions(D.seed_regions([150.0], [210.0], 1255.0) + "circle(301,1256,5)\ncircle(511,1256,5)\n")
    left, right = E.seeds_from_regions(regs, f)
    np.testing.assert_allclose(left, [150.0, 300.0])
    np.testing.assert_allclose(right, [210.0, 510.0])
    np.testing.assert_allclose(E.parse_list("3, 1 2 x"), [1.0, 2.0, 3.0])
    assert E.format_list([2, 1]) == "1.0, 2.0"


def test_traceorders_edit_hook_gets_image_and_row():
    from test_trace import _synthetic_flat

    from firehose_pyro.echelle import trace as T
    img = _synthetic_flat()[0]
    seen = {}

    def edit(fsum, xl, xr, image=None, row=None):
        seen.update(n=fsum.size, image=image is not None, row=row)
        return xl, xr
    T.traceorders(img, y1=250, y2=260, check_orders=False, edit_edges=edit)
    assert seen == {"n": img.shape[1], "image": True, "row": 255.0}
    with pytest.raises(T.TraceError):
        T.traceorders(img, y1=250, y2=260, check_orders=False, edit_edges=lambda *a, **k: (None, None))


# ----------------------------------------------------------------- Qt dialogs (offscreen)
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class RecDisplay(D.NullDisplay):
    """Headless display that claims to be interactive and returns canned user input."""
    interactive = True

    def __init__(self, regions_text="", cross=None):
        super().__init__()
        self.regions_text, self.cross = regions_text, cross
        self.modes = []

    def get_regions(self, selected=False):
        return D.parse_regions(self.regions_text)

    def crosshair(self):
        return self.cross

    def set_mode(self, mode):
        self.modes.append(mode)


def test_aperture_dialog(app):
    left, right = _slits(ny=200)
    img = np.random.default_rng(1).normal(0, 1, (200, 2048))
    cols = np.arange(2048)
    for k in range(21):
        img += 30 * np.exp(-0.5 * ((cols[None, :] - (left[k][:, None] + 0.3 * 50)) / 2.0) ** 2)
    disp = RecDisplay("image\npoint(116.1,51) # point=x\npoint(1015.6,101)\n", cross=(565.6 + 0.3, 150.0))
    dlg = A.build_aperture_dialog(img, None, (left, right), box_rad=6.0, title="frame 3050", display=disp)
    assert dlg.size.value() == 6.0 and dlg.b_ds9.isEnabled()
    dlg.marks_from_ds9()
    assert [m.order for m in dlg.marks] == [31, 21] and "2 mark(s)" in dlg.status.text()
    dlg.mark_from_crosshair()
    assert len(dlg.marks) == 3 and dlg.marks[-1].order == 26
    fr = dlg.center_fractions()
    assert np.all(np.abs(fr - 0.3) < 0.05)
    dlg.order_box.setValue(25)
    x, p = dlg.profile(dlg._k())
    assert abs(x[np.argmax(p)] - 0.3) < 0.03
    dlg.show_in_ds9()
    t = disp.log[-1].info["text"]
    assert "tag={trace}" in t and "tag={aperture}" in t and t.count("point=cross") == 3
    dlg.units.setCurrentIndex(1)
    dlg.size.setValue(1.0)
    dlg.accept_apertures()
    ans = dlg.answer
    assert dlg.outcome == "ok" and ans["xx"].shape == (21, 200)
    np.testing.assert_allclose(ans["box_rad"], A.aperture_radius(1.0, "arcsec"))
    # table edit: interpolation-table row
    dlg2 = A.build_aperture_dialog(img, None, (left, right), mode="proftable")
    assert "Interpolation table" in dlg2.status.text() and not dlg2.b_ds9.isEnabled()
    dlg2.b_add.click()
    dlg2.table.item(0, 1).setText("0.7")
    assert dlg2.marks[0].frac == pytest.approx(0.7)
    dlg2.fit_profile()
    assert dlg2.use_fit.isChecked()
    dlg2.accept_apertures()
    assert callable(dlg2.answer["prof_fit"])
    dlg3 = A.build_aperture_dialog(img, None, (left, right))
    dlg3.use_automatic()
    assert dlg3.answer is None and dlg3.outcome == "auto"


def test_aperture_ask_outcomes(app, monkeypatch):
    from PyQt6.QtWidgets import QDialog

    from firehose_pyro.echelle.pipeline import SkipExposure
    left, right = _slits(ny=50)
    img = np.zeros((50, 2048))
    monkeypatch.setattr(QDialog, "exec", lambda self: self.skip())
    with pytest.raises(SkipExposure):
        A.ApertureDialog.ask(img, None, (left, right))
    monkeypatch.setattr(QDialog, "exec", lambda self: self.accept_apertures())
    ans = A.ApertureDialog.ask(img, None, (left, right), box_rad=None)
    np.testing.assert_allclose(ans["box_rad"], 10.0)                       # IDL default box_rad
    np.testing.assert_allclose(ans["xx"], left + 25.0)
    disp = RecDisplay()
    inter = A.make_findobj_inter(disp)
    inter(img, None, (left, right), None, "t", "xy")
    assert disp.log[0].info["limits"] == (-100.0, 100.0) and disp.modes == ["region"]


def test_edge_dialog(app, monkeypatch):
    f = _fsum()
    disp = RecDisplay(D.seed_regions([150.0, 300.0], [210.0], 1255.0) + "circle(511,1256,5)\n")
    dlg = E.build_edge_dialog(f, np.array([150.0, 300.0]), np.array([210.0]), image=np.zeros((10, 600)),
                              row=1255.0, display=disp, norders=3)
    assert "2 left, 1 right" in dlg.status.text()
    dlg.add(452.0, "left")
    dlg.add(358.0, "right")
    assert dlg.left.tolist() == [150.0, 300.0, 450.0] and dlg.right.tolist() == [210.0, 360.0]
    dlg.delete_nearest(359.0)
    assert dlg.right.tolist() == [210.0]
    dlg.right_edit.setText("210, 360, 510")
    dlg._from_text()
    assert dlg.status.text().endswith("OK")
    dlg.show_in_ds9()
    assert disp.log[0].kind == "image" and "tag={left}" in disp.log[1].info["text"] and disp.modes == ["region"]
    dlg.read_from_ds9()
    assert dlg.left.tolist() == [150.0, 300.0] and dlg.right.tolist() == [210.0, 510.0]
    dlg.reset()
    assert dlg.left.tolist() == [150.0, 300.0]

    # ask(): invalid input -> "Try again?" No -> original edges; valid -> edited edges
    def exec_add(self):
        self.set_edges([150.0, 300.0, 450.0], [210.0, 360.0, 510.0])
        return True
    monkeypatch.setattr(E, "build_edge_dialog", lambda *a, **k: _Fake(a, ok=True, edges=([1.0], [2.0])))
    out = E.EdgeEditDialog.ask(f, np.array([5.0]), np.array([6.0]), norders=3)
    assert out[0].tolist() == [5.0] and out[1].tolist() == [6.0]
    monkeypatch.setattr(E, "build_edge_dialog",
                        lambda *a, **k: _Fake(a, ok=True, edges=([150.0, 300.0, 450.0], [210.0, 360.0, 510.0])))
    out = E.EdgeEditDialog.ask(f, None, None, norders=3)
    assert out[0].tolist() == [150.0, 300.0, 450.0]
    monkeypatch.setattr(E, "build_edge_dialog", lambda *a, **k: _Fake(a, ok=False, edges=None))
    assert E.EdgeEditDialog.ask(f, None, None, norders=3) == (None, None)


class _Fake:
    def __init__(self, args, ok, edges):
        self.ok, self.edges = ok, edges

    def exec(self):
        return self.ok

    def result_edges(self):
        return np.asarray(self.edges[0]), np.asarray(self.edges[1])

    def ask_retry(self, msg):
        return False


# ----------------------------------------------------------------- main window hooks
def test_main_window_hooks(app, tmp_path):
    from firehose_pyro.echelle import objstruct as OS
    from firehose_pyro.gui import main_window as MW
    w = MW.FirehoseWindow(rawdir=str(tmp_path) + "/", reduxdir=str(tmp_path) + "/")
    try:
        assert w.findobj_inter_hook == w.findobj_inter and w.trace_edit_hook == w.edit_edges
        cb = w.pipeline_callbacks(type("T", (), {"check": lambda self: None})())
        assert cb.tilts_chk is None and cb.extract_chk is None              # headless: no ds9 displays
        disp = RecDisplay()
        w.display = disp
        prompts = []
        w.prompt_continue = lambda text: prompts.append(("c", text))
        w.prompt_more = lambda text: (prompts.append(("m", text)), False)[1]   # "Stop showing these"
        cb = w.pipeline_callbacks(type("T", (), {"check": lambda self: None})())
        assert cb.tilts_chk == w.tilts_chk and cb.extract_chk == w.extract_chk and cb.findobj_chk == w.findobj_chk
        o = OS.empty(1)
        w.findobj_chk(np.zeros((10, 10)), o)
        rect = np.zeros((20, 30))
        w.tilts_chk("traces", islit=2, rect=rect, xfit=np.zeros((20, 1)))
        w.tilts_chk("traces", islit=3, rect=rect, xfit=np.zeros((20, 1)))     # muted after "Stop showing"
        w.extract_chk(np.zeros((10, 10)), np.zeros((10, 10)), o)
        w.flat_chk("display", {"image": np.zeros((4, 4)), "min": 0.9, "max": 1.1, "title": "pixel flat"})
        w.flat_chk("illum_fit", {})
        w.trace_chk(np.zeros((10, 10)), np.zeros((21, 10)), np.ones((21, 10)))
        kinds = [p[0] for p in prompts]
        assert kinds == ["c", "m", "m", "m", "c"]
        titles = [s.title for s in disp.log if s.kind == "image"]
        assert sum("wavepix" in t for t in titles) == 1 and any("residual" in t for t in titles)
    finally:
        w.close()
