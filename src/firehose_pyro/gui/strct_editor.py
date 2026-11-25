"""FireStruct editor: port of ``Utils/fire_editstrct.pro`` (``fire_editstrct``), plus the
"Play with firestrct" console (``Utils/play_with_firestrct.pro``).

IDL ``fire_editstrct`` showed a multi-select ``WIDGET_LIST`` of preformatted rows
(``Index Filename Object Type Exp. Slit Obj.ID Telluric.Frames Arc``) under a toolbar of
buttons (Change ObjID / Change Type / Change Name / Change Telluric / Change Arc / Done), each
asking for one value and applying it to all selected rows. Here the list is a
:class:`QTableView` on :class:`FireStructModel`: the same columns by default ("Show all
fields" shows every FireStruct field), the same toolbar buttons with the same semantics
(functions :func:`change_objid` ... :func:`change_arc`, which have no Qt dependency), and in
addition every cell can be edited in place (values are converted to the field's type as IDL
struct assignment does).

On Done, as in IDL: ``update_firestrct_flat_arc_info`` and ``update_firestrct_tell_info``
run on the edited copy, which is written to ``fitsname`` (when given) and handed back.
Deviation: a Cancel button discards the edits (IDL's Cancel was commented out, so closing
the window always kept them); closing the window with the title-bar button also cancels.
"""
from __future__ import annotations

import code
import io
import os
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout

from PyQt6.QtCore import QAbstractTableModel, Qt
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableView,
    QVBoxLayout,
)

from firehose_pyro.io import firestrct_update
from firehose_pyro.io.firestrct import FIELD_NAMES, FireStruct
from firehose_pyro.io.naming import fitnum, names_to_list

EXPTYPES = ["LD", "FLAT", "SCIENCE", "ARC", "TELL", "Unknown", "SKY"]   # x_guilist in fire_editstrct_chgtype

# (header, field) of the IDL list rows (fire_editstrct_mklist)
COMPACT_COLUMNS: list[tuple[str, str | None]] = [
    ("Index", None), ("Filename", "fitsfile"), ("Object", "object"), ("Type", "exptype"), ("Exp.", "exptime"),
    ("Slit", "slit"), ("Obj.ID", "obj_id"), ("Telluric.Frames", "tfiles"), ("Arc", "arcfile"),
]


# ----------------------------------------------------------------- edit operations (no Qt)
def change_objid(fs: FireStruct, rows: Sequence[int], obj_id: int) -> None:
    """``fire_editstrct_chgobjid``."""
    for i in rows:
        fs[i].obj_id = int(obj_id)


def change_type(fs: FireStruct, rows: Sequence[int], exptype: str) -> None:
    """``fire_editstrct_chgtype``."""
    for i in rows:
        fs[i].exptype = exptype.strip()


def change_name(fs: FireStruct, rows: Sequence[int], name: str) -> None:
    """``fire_editstrct_chgname``: rename; if another exposure already has that name with a
    different ``obj_id``, adopt that id ("Found another exposure of this object, amending obj_id").

    IDL compares against ``cmm_fire[cmm_indx].obj_id`` (an array when several rows are
    selected); the comparison is done per selected row here.
    """
    name = name.strip()
    rows = list(rows)
    for i in rows:
        fs[i].object = name
    for i in rows:
        match = [j for j, r in enumerate(fs) if r.object.strip() == name and r.obj_id != fs[i].obj_id]
        if match:
            fs[i].obj_id = fs[match[0]].obj_id


def change_telluric(fs: FireStruct, rows: Sequence[int], tells: Sequence[str]) -> bool:
    """``fire_editstrct_chgtelluric``: set ``TFILES`` and copy the first telluric's ``ARCS`` to ``TARCS``.

    Returns False (IDL: "Problems, more than one index ...") when the first telluric is not
    found exactly once by file name; ``TFILES`` is set regardless, as in IDL.
    """
    if not tells:
        return False
    for i in rows:
        fs[i].tfiles = names_to_list(list(tells))
    newtell = os.path.basename(tells[0]).strip()
    hits = [j for j, r in enumerate(fs) if r.fitsfile.strip() == newtell]
    if len(hits) != 1:
        return False
    for i in rows:
        fs[i].tarcs = fs[hits[0]].arcs
    return True


def change_arc(fs: FireStruct, rows: Sequence[int], newarc: str) -> None:
    """``fire_editstrct_chgarc``: set ``ARCFILE``/``ARCS``; for TELL rows also the ``TARCS`` of
    every record whose ``TFILES`` mentions that telluric."""
    newfile = os.path.basename(newarc).strip()
    for i in rows:
        fs[i].arcfile = newfile
        fs[i].arcs = names_to_list([newarc])
    for i in rows:
        if fs[i].exptype.strip() == "TELL":
            tellnum = fitnum(fs[i].fitsfile)
            for r in fs:
                if tellnum in r.tfiles:
                    r.tarcs = fitnum(newfile)


def finish_edits(fs: FireStruct, fitsname: str | None = None) -> FireStruct:
    """End of ``fire_editstrct``: consistency passes, then ``mwrfits`` to ``fitsname``."""
    firestrct_update.update_flat_arc_info(fs)
    firestrct_update.update_tell_info(fs)
    if fitsname:
        fs.write(fitsname)
    return fs


# ----------------------------------------------------------------- model
class FireStructModel(QAbstractTableModel):
    """Table model over a FireStruct (rows = records). Editable except Index and HDR."""

    def __init__(self, fs: FireStruct, all_fields: bool = False, parent=None):
        super().__init__(parent)
        self.fs = fs
        self.set_all_fields(all_fields, reset=False)

    def set_all_fields(self, all_fields: bool, reset: bool = True) -> None:
        if reset:
            self.beginResetModel()
        self.all_fields = all_fields
        if all_fields:
            self.columns = [("Index", None)] + [(f.upper(), f) for f in FIELD_NAMES]
        else:
            self.columns = list(COMPACT_COLUMNS)
        if reset:
            self.endResetModel()

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.fs)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.columns)

    def field(self, col: int) -> str | None:
        return self.columns[col][1]

    def _text(self, row: int, fieldname: str | None) -> str:
        if fieldname is None:
            return str(row)
        rec = self.fs[row]
        v = getattr(rec, fieldname)
        if fieldname == "hdr":
            return "" if v is None else f"({len(v)} cards)"
        if fieldname == "fitsfile" and not self.all_fields:
            return os.path.basename(v)
        if fieldname == "exptime" and not self.all_fields:
            return str(int(v))
        if isinstance(v, float):
            return f"{v:.10g}"
        return str(v)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        f = self.field(index.column())
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if role == Qt.ItemDataRole.EditRole and f is not None and f != "hdr":
                v = getattr(self.fs[index.row()], f)
                return f"{v:.10g}" if isinstance(v, float) else str(v)
            return self._text(index.row(), f)
        if role == Qt.ItemDataRole.TextAlignmentRole and f in (None, "exptime", "obj_id"):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return self.columns[section][0]
        return None

    def flags(self, index):
        base = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        f = self.field(index.column())
        if f is not None and f != "hdr":
            base |= Qt.ItemFlag.ItemIsEditable
        return base

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        f = self.field(index.column())
        if f is None or f == "hdr":
            return False
        try:
            self.fs[index.row()].set(f, value)
        except (ValueError, TypeError):
            return False
        self.dataChanged.emit(self.index(index.row(), 0), self.index(index.row(), self.columnCount() - 1))
        return True

    def refresh(self) -> None:
        self.beginResetModel()
        self.endResetModel()


# ----------------------------------------------------------------- dialog
class StructEditor(QDialog):
    """``fire_editstrct`` window. Works on a copy; :attr:`result_fs` is the edited struct after Done."""

    def __init__(self, fs: FireStruct, fitsname: str | None = None, rawpath: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("fire_editstrct")
        self.fitsname = fitsname
        self.rawpath = rawpath or ""
        self.fs = FireStruct([r.copy() for r in fs])
        self.result_fs: FireStruct | None = None
        lay = QVBoxLayout(self)

        bar = QFrame()
        bar.setFrameShape(QFrame.Shape.StyledPanel)
        tb = QHBoxLayout(bar)
        tb.addStretch(1)
        self.buttons: dict[str, QPushButton] = {}
        for text, slot in (("Change ObjID", self.on_chgobjid), ("Change Type", self.on_chgtype),
                           ("Change Name", self.on_chgname), ("Change Telluric", self.on_chgtell),
                           ("Change Arc", self.on_chgarc), ("Done", self.on_done), ("Cancel", self.reject)):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            tb.addWidget(b)
            self.buttons[text] = b
        tb.addStretch(1)
        lay.addWidget(bar)

        self.all_fields = QCheckBox("Show all fields")
        self.all_fields.toggled.connect(self._toggle_fields)
        lay.addWidget(self.all_fields)

        self.model = FireStructModel(self.fs, parent=self)
        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                  | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.view.verticalHeader().setVisible(False)
        self.view.verticalHeader().setDefaultSectionSize(self.view.fontMetrics().lineSpacing() + 6)
        self.view.horizontalHeader().setStretchLastSection(True)
        self.view.setAlternatingRowColors(True)
        self.view.resizeColumnsToContents()
        lay.addWidget(self.view)
        fm = self.view.fontMetrics()
        nrows = min(30, len(self.fs))            # IDL: ysize = 30 < n_elements(list); xsize = 120
        self.resize(fm.horizontalAdvance("M") * 120 + 40, fm.lineSpacing() * (nrows + 2) + 140)

        # hooks for tests / scripting: replace the value prompts
        self.ask_int = lambda title, default: QInputDialog.getInt(self, title, title, default, -10000, 100000)
        self.ask_item = lambda title, items: QInputDialog.getItem(self, title, title, items, 0, False)
        self.ask_text = lambda title: QInputDialog.getText(self, title, title)
        self.ask_files = lambda multi: (
            QFileDialog.getOpenFileNames(self, "Choose telluric files", self.rawpath, "FITS (*.fits)")[0] if multi
            else QFileDialog.getOpenFileName(self, "Choose arc file", self.rawpath, "FITS (*.fits)")[0])

    def _toggle_fields(self, on: bool) -> None:
        self.model.set_all_fields(on)
        self.view.resizeColumnsToContents()

    def selected_rows(self) -> list[int]:
        return sorted({ix.row() for ix in self.view.selectionModel().selectedRows()})

    def _rows_or_warn(self) -> list[int]:
        rows = self.selected_rows()
        if not rows:
            import logging
            logging.getLogger(__name__).warning("fire_editstrct: Select entry first!")
        return rows

    def _changed(self, rows) -> None:
        self.model.refresh()
        sm = self.view.selectionModel()
        for r in rows:
            sm.select(self.model.index(r, 0), sm.SelectionFlag.Select | sm.SelectionFlag.Rows)

    def on_chgobjid(self):
        rows = self._rows_or_warn()
        if rows:
            val, ok = self.ask_int("Object ID", -1)
            if ok:
                change_objid(self.fs, rows, val)
                self._changed(rows)

    def on_chgtype(self):
        rows = self._rows_or_warn()
        if rows:
            val, ok = self.ask_item("Type", EXPTYPES)
            if ok:
                change_type(self.fs, rows, val)
                self._changed(rows)

    def on_chgname(self):
        rows = self._rows_or_warn()
        if rows:
            val, ok = self.ask_text("Name")
            if ok:
                change_name(self.fs, rows, val)
                self._changed(rows)

    def on_chgtell(self):
        rows = self._rows_or_warn()
        if rows:
            files = self.ask_files(True)
            if files:
                if not change_telluric(self.fs, rows, files):
                    import logging
                    logging.getLogger(__name__).warning(
                        "fire_editstrct: telluric %s not found exactly once in the structure; TARCS not updated",
                        os.path.basename(files[0]))
                self._changed(rows)

    def on_chgarc(self):
        rows = self._rows_or_warn()
        if rows:
            f = self.ask_files(False)
            if f:
                change_arc(self.fs, rows, f)
                self._changed(rows)

    def on_done(self):
        self.result_fs = finish_edits(self.fs, self.fitsname)
        self.accept()


# ----------------------------------------------------------------- play console
class PlayConsole(QDialog):
    """"Play with firestrct": IDL dropped into a ``stop`` in ``play_with_firestrct`` with
    ``firestrct`` in scope; here, a small Python console with ``firestrct`` (alias ``fs``) bound to
    the loaded struct. Changes apply in memory but are NOT saved (as in IDL)."""

    BANNER = ("play_with_firestrct:  Make any changes to firestrct, then close this window.\n"
              "  useful functions:\n"
              "    scis = firestrct.scis()   ;; indices of science objects\n"
              "    tells = firestrct.tells() ;; indices of tellurics\n"
              "    firestrct[i].object, firestrct[i].set('tfiles', [...]), ...\n")

    def __init__(self, fs: FireStruct, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Play with firestrct")
        import numpy as np
        self.interp = code.InteractiveInterpreter({"firestrct": fs, "fs": fs, "np": np})
        lay = QVBoxLayout(self)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.out.setPlainText(self.BANNER)
        self.inp = QLineEdit()
        self.inp.setFont(self.out.font())
        self.inp.returnPressed.connect(self._enter)
        lay.addWidget(self.out)
        lay.addWidget(self.inp)
        self._buf: list[str] = []
        self.resize(700, 400)

    def run_line(self, line: str) -> str:
        self._buf.append(line)
        src = "\n".join(self._buf)
        f = io.StringIO()
        with redirect_stdout(f), redirect_stderr(f):
            more = self.interp.runsource(src, "<firestrct>")
        if not more:
            self._buf = []
        prompt = "... " if len(self._buf) > 1 or (more and len(self._buf) == 1 and line != src) else ">>> "
        text = f"{prompt}{line}\n{f.getvalue()}".rstrip("\n")
        self.out.appendPlainText(text)
        return f.getvalue()

    def _enter(self):
        line = self.inp.text()
        self.inp.clear()
        self.run_line(line)
