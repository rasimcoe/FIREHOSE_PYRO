"""Interactive arc-line identification dialog (x_identify port), driven headless."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication  # noqa: E402

from firehose_pyro.gui.arc_identify import ArcIdentifyDialog  # noqa: E402
from firehose_pyro.longslit.wavecal import (  # noqa: E402
    fire_reidentify,
    load_archive,
    read_linelist,
    seed_lines,
    solve_1d,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _arc(shift=20.0):
    a = load_archive()
    xx = np.arange(2048.0)
    arc = np.full(2048, 30.0)
    for p in a.pix:
        arc += 2500.0 * np.exp(-0.5 * ((xx - (p + shift)) / 2.5) ** 2)
    return a, arc


def test_seed_marks_reidentified_list_lines():
    a, arc = _arc()
    r = fire_reidentify(arc, a)
    st = seed_lines(r)
    assert st.wave.size == read_linelist().wave.size
    assert st.marked.sum() >= 30
    i = int(np.argmin(np.abs(st.wave - 8264.534)))
    assert st.marked[i] and abs(st.pix[i] - (a.pix[0] + 20.0)) < 0.3


def test_dialog_fit_delete_mark_and_result(app):
    a, arc = _arc()
    r = fire_reidentify(arc, a)
    fit0 = solve_1d(r, a)
    dlg = ArcIdentifyDialog(arc, seed_lines(r), a.calib, fit=fit0)
    assert not dlg.waveplot
    dlg.key("F")                                     # fit -> wavelength axis
    assert dlg.waveplot and dlg.fit is not None and dlg.fit.fitstr.rms < 6.0
    n0 = int(dlg.lines.marked.sum())
    i = int(np.argmin(np.abs(dlg.lines.wave - 12455.93)))
    dlg.cursor = (float(dlg.lines.wave[i]), 0.0)
    dlg.key("d")                                     # delete the line under the cursor (wavelength mode)
    assert not dlg.lines.marked[i] and dlg.lines.marked.sum() == n0 - 1
    dlg.toggle_axis()                                # back to pixels, re-mark it by giving the wavelength
    assert not dlg.waveplot
    assert dlg.mark_line(a.pix[i] + 20.0 if i < a.pix.size else 1120.6, wave=12455.93)
    assert dlg.lines.marked[i]
    dlg.key("D")
    assert dlg.lines.marked.sum() == 0
    dlg.key("F")                                     # needs 3 lines: refuses
    assert "at least 3" in dlg.message.text()
    dlg.close()


def test_dialog_order_change_and_done(app):
    a, arc = _arc()
    r = fire_reidentify(arc, a)
    dlg = ArcIdentifyDialog(arc, seed_lines(r), a.calib, fit=solve_1d(r, a))
    dlg.nord.setValue(6)
    dlg.finish()
    st, fit = dlg.result()
    assert fit.fitstr.nord == 6 and st.marked.sum() == fit.gdpt.size + fit.rejpt.size
    assert dlg.result()[1] is fit


def test_auto_id_more_recovers_deleted_lines(app):
    a, arc = _arc()
    r = fire_reidentify(arc, a)
    dlg = ArcIdentifyDialog(arc, seed_lines(r), a.calib, fit=solve_1d(r, a))
    dlg.key("F")
    keep = dlg.marked_indices()
    dlg.lines.marked[keep[::2]] = False              # drop half the lines
    dlg.key("L")
    assert dlg.lines.marked.sum() >= 0.9 * keep.size
