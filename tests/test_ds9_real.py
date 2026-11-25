"""Integration tests against a real SAOImage ds9 over XPA (``XPA_METHOD=local``).

Marked ``ds9``; skipped unless ds9 and the XPA tools (``xpaaccess`` etc.) are found by
:func:`firehose_pyro.gui.display.find_xpa_tools`/:func:`find_ds9`, and the golden bundle exists.
A private ds9 (XPA name ``fhpytest``) is started for the module and closed at the end, so a ds9
the user has open is never touched. Screenshots go to
``~/DATA/FIRE/jan19_pyro/work/ds9/screenshots/`` (``$FIREHOSE_DS9_SHOTS`` overrides).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from firehose_pyro.gui import aperture_tool as A
from firehose_pyro.gui import display as D
from firehose_pyro.gui import edge_editor as E
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.ds9
TARGET = "fhpytest"
_APP = None
WORK = Path(os.path.expanduser("~/DATA/FIRE/jan19_pyro/work/ds9"))


def _redux() -> Path | None:
    root = golden_root()
    p = root / "jan19" / "redux" if root else None
    return p if p is not None and (p / "Final" / "f3050.fits.gz").is_file() else None


@pytest.fixture(scope="module")
def ds9():
    tools = D.find_xpa_tools()
    if tools is None:
        pytest.skip("xpaaccess/xpaset/xpaget not found (set FIREHOSE_XPA_DIR or install XPA)")
    if D.find_ds9() is None:
        pytest.skip("ds9 not found (set FIREHOSE_DS9)")
    if _redux() is None:
        pytest.skip("golden bundle (Final/f3050.fits.gz) not available")
    tmp = WORK / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    d = D.XPADisplay(target=TARGET, tools=tools, tmpdir=str(tmp))
    if not d.launch():
        pytest.skip("ds9 did not start")
    d.set("width", "1000")
    d.set("height", "900")
    yield d
    d.exit()


@pytest.fixture(scope="module")
def shots() -> Path:
    p = Path(os.environ.get("FIREHOSE_DS9_SHOTS", WORK / "screenshots"))
    p.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture(scope="module")
def golden():
    from astropy.io import fits

    from firehose_pyro.echelle import objstruct as OS
    from firehose_pyro.echelle.traceset import read_orders
    red = _redux()
    with fits.open(red / "Final" / "f3050.fits.gz") as h:
        sci, ivar, sky, pix, mivar, obj = (h[i].data.astype(np.float64) for i in range(6))
    omask, slits = read_orders(red / "Flat" / "Orders_3010.fits")
    objstr, _ = OS.read(red / "Object" / "Obj_3050.fits")
    return dict(sci=sci, sky=sky, obj=obj, mivar=mivar, omask=omask, slits=slits, objstr=objstr, red=red)


def test_load_orientation_and_scale(ds9, golden):
    img = (golden["sci"] - golden["sky"]).astype(np.float32)
    ds9.show_image(img, title="f3050 sci-sky", limits=(-70, 70), mode=None)
    assert ds9.get("file").endswith(".fits")
    assert ds9.get("fits", "size").split() == ["2048", "2048"]
    # numpy img[j, i] is ds9 image pixel (i+1, j+1): orders vertical as in xatv
    for i, j in ((100, 200), (1500, 30), (777, 1999)):
        v = float(ds9.get("data", "image", str(i + 1), str(j + 1), "1", "1", "yes"))
        assert v == pytest.approx(float(img[j, i]), rel=1e-5, abs=1e-4)
    assert [float(x) for x in ds9.get("scale", "limits").split()] == [-70.0, 70.0]
    ds9.show_image(img, mode="zscale")
    assert ds9.get("scale", "mode") == "zscale"
    assert ds9.last_error == ""


def test_load_cmd_file_and_fits(ds9, golden):
    """The Phase-5 question: both 'file <path>' and 'fits <path>' load a file in ds9 8.x."""
    path = str(golden["red"] / "Final" / "f3050.fits.gz") + "[2]"
    for cmd in ("file", "fits"):
        ds9.set("regions", "delete", "all")
        r = ds9.set(cmd, path)
        assert r.returncode == 0 and ds9.get("file").endswith("f3050.fits.gz[2]")
    ds9.show_file(str(golden["red"] / "Flat" / "Pixflat_3004to3011.fits"), limits=(0.9, 1.1))
    assert ds9.get("file").endswith("Pixflat_3004to3011.fits")
    assert [float(x) for x in ds9.get("scale", "limits").split()] == [0.9, 1.1]


def test_order_edges_overlay(ds9, golden, shots):
    left, right = golden["slits"].left.eval(), golden["slits"].right.eval()
    ds9.show_orders(golden["sci"], left, right, title="f3050 with Orders_3010")
    regs = ds9.get_regions()
    segs = [r for r in regs if r.shape == "segment"]
    assert len(segs) == 42 and {tuple(r.tags) for r in segs} == {("left",), ("right",)}
    assert sum(r.shape == "text" for r in regs) == 21
    v = [r for r in segs if r.tags == ["left"]][0].vertices()
    np.testing.assert_allclose(v[:, 0], left[0, v[:, 1].round().astype(int)], atol=0.01)   # round trip
    assert ds9.save_png(str(shots / "orders_f3050.png"))


def test_findobj_and_extract_displays(ds9, golden, shots):
    g = golden
    tmp = (g["sci"] - g["sky"]) * (g["omask"] > 0)
    ds9.findobj_chk(tmp, g["objstr"])
    regs = ds9.get_regions()
    assert sum("trace" in r.tags for r in regs) == 21
    assert ds9.save_png(str(shots / "findobj_f3050.png"))
    inord = g["omask"] > 0
    ds9.extract_chk((g["sci"] - g["sky"]) * inord, (g["sci"] - g["sky"] - g["obj"]) * np.sqrt(g["mivar"]) * inord,
                    g["objstr"])
    assert ds9.get("frame") == "2" and [float(x) for x in ds9.get("scale", "limits").split()] == [-6.0, 6.0]
    assert ds9.save_png(str(shots / "extract_resid_f3050.png"))
    ds9.set("frame", "frameno", "1")
    assert [float(x) for x in ds9.get("scale", "limits").split()] == [-50.0, 200.0]
    assert ds9.save_png(str(shots / "extract_skysub_f3050.png"))
    ds9.set("frame", "delete")
    assert ds9.get("frame", "all").split() == ["2"]


def test_user_regions_read_back(ds9, golden, shots):
    """Regions created by the user (here with xpaset regions) come back as object marks."""
    left, right = A.edges_of(golden["slits"])
    ds9.show_image(golden["sci"] - golden["sky"], limits=(-100, 100), mode=None)
    ds9.regions(D.edge_regions(left, right, step=32))
    x0 = left[5, 1000] + 0.4 * (right[5, 1000] - left[5, 1000])
    x1 = left[15, 700] + 0.45 * (right[15, 700] - left[15, 700])
    ds9.set_stdin(f"image\npoint({x0 + 1:.2f},1001) # point=circle\ncircle({x1 + 1:.2f},701,6) # color=red\n"
                  "box(5,5,4,4,0)\n", "regions")
    marks, outside = A.marks_from_regions(ds9.get_regions(), left, right)
    assert outside == 1 and [m.order for m in marks] == [26, 16]
    assert [round(m.frac, 2) for m in marks] == [0.4, 0.45]
    sel = ds9.get_regions(selected=True)
    assert isinstance(sel, list)
    ds9.set_mode("crosshair")
    ds9.set("crosshair", f"{x0 + 1:.2f}", "1001", "image")
    cx = ds9.crosshair()
    assert cx is not None and abs(cx[0] - x0) < 0.6 and abs(cx[1] - 1000) < 0.6
    assert A.locate(cx[0], cx[1], left, right)[0] == 5
    ds9.set_mode("region")
    assert ds9.get("mode") == "region"
    assert ds9.save_png(str(shots / "user_marks_f3050.png"))


def test_edge_seeds_round_trip(ds9, golden, shots):
    """fire_traceorders /INTER seeds as ds9 line regions; moved/deleted/added seeds come back."""
    from astropy.io import fits

    from firehose_pyro.echelle.trace import sawtooth_image
    flat = fits.getdata(golden["red"] / "Flat" / "Pixflat_3004to3011.fits").astype(np.float32)
    left, right = A.edges_of(golden["slits"])
    row = 1255
    xl, xr = left[:, row] + 4.0, right[:, row] - 2.0          # unpadded edges
    fsum = np.median(sawtooth_image(np.where(np.isfinite(flat), flat * 3000, 0), 13)[1250:1261], axis=0)
    ds9.show_image(flat, title="seeds", limits=(0.9, 1.1), mode=None)
    ds9.regions(D.seed_regions(xl, xr, row))
    regs = ds9.get_regions()
    nl, nr = E.seeds_from_regions(regs, fsum)
    np.testing.assert_allclose(nl, np.sort(xl), atol=0.01)
    np.testing.assert_allclose(nr, np.sort(xr), atol=0.01)
    assert ds9.save_png(str(shots / "edge_seeds_pixflat3004.png"))
    # "user" edits: delete the seeds of order 31 and re-add its left seed as a plain circle
    ds9.set("regions", "delete", "all")
    keep = D.seed_regions(xl[1:], xr[1:], row)
    ds9.set_stdin(keep + f"image\ncircle({xl[0] + 1:.2f},{row + 1},5)\n", "regions")
    nl2, nr2 = E.seeds_from_regions(ds9.get_regions(), np.where(np.arange(fsum.size) < xl[0] + 3, 1.0, fsum))
    assert nl2.size == 21 and nr2.size == 20
    assert E.validate(nl2) == "" and "20 found" in E.validate(nr2)


def test_dialogs_with_real_ds9(ds9, golden, shots):
    """The aperture tool and the edge editor driving the real ds9 (dialogs offscreen, not exec'd)."""
    pytest.importorskip("PyQt6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    global _APP
    _APP = QApplication.instance() or QApplication([])
    g = golden
    left, right = A.edges_of(g["slits"])
    img = (g["sci"] - g["sky"]) * (g["omask"] > 0)
    A.make_findobj_inter(ds9)  # the hook itself execs the dialog; here: its ds9 part + the dialog methods
    ds9.show_image(img, limits=(-100, 100), mode=None)
    ds9.regions(D.edge_regions(left, right, step=32))
    tr = g["objstr"]["TRACE"][:, :2048]
    frac = [(tr[k, r] - left[k, r]) / (right[k, r] - left[k, r]) for k, r in ((4, 1100), (12, 900))]
    ds9.set_stdin(f"image\npoint({tr[4, 1100] + 1:.2f},1101) # point=x\npoint({tr[12, 900] + 1:.2f},901)\n",
                  "regions")
    dlg = A.build_aperture_dialog(img, None, g["slits"], box_rad=None, title="Obj 3050", display=ds9)
    dlg.marks_from_ds9()
    assert [m.order for m in dlg.marks] == [27, 19]
    np.testing.assert_allclose([m.frac for m in dlg.marks], frac, atol=0.01)
    dlg.show_in_ds9()
    regs = ds9.get_regions()
    assert sum("trace" in r.tags for r in regs) == 21 and sum("aperture" in r.tags for r in regs) == 42
    dlg.marks_from_ds9()                                    # redraw keeps the user's marks readable
    assert len(dlg.marks) == 2
    assert ds9.save_png(str(shots / "aperture_tool_f3050.png"))
    dlg.accept_apertures()
    xx = dlg.answer["xx"]
    assert np.median(np.abs(xx[4] - tr[4])) < 1.5           # close to the IDL trace near the marks

    from firehose_pyro.echelle.trace import sawtooth_image
    flat = np.where(g["omask"] > 0, 3000.0, 50.0).astype(np.float32)
    fsum = np.median(sawtooth_image(flat, 13)[1250:1261], axis=0)
    xl, xr = left[:, 1255] + 4.0, right[:, 1255] - 2.0
    ed = E.build_edge_dialog(fsum, xl, xr, image=flat, row=1255.0, display=ds9)
    ed.show_in_ds9()
    ds9.set_stdin(f"image\ncircle({xl[10] + 30:.2f},1256,5)\n", "regions")   # a user-made extra seed
    ed.read_from_ds9()
    assert ed.left.size + ed.right.size == 43
    assert ds9.save_png(str(shots / "edge_editor_seeds.png"))


def test_tilt_overlay(ds9, shots):
    ns, ny = 60, 2048
    rect = np.zeros((ns, ny), np.float32)
    s = np.arange(ns)[:, None]
    xfit = np.array([300.0, 800.0, 1500.0])[None, :] - 0.22 * (s - ns / 2)
    cols = np.arange(ny)[None, :]
    for g in range(3):
        rect += 150 * np.exp(-0.5 * ((cols - xfit[:, g:g + 1]) / 2.0) ** 2).astype(np.float32)
    assert ds9.tilts_chk("traces", islit=4, rect=rect, xfit=xfit, xpos=xfit + 0.1)
    regs = ds9.get_regions()
    assert sum(r.shape == "segment" for r in regs) == 3
    assert ds9.save_png(str(shots / "tilts_synthetic.png"))
