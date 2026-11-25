"""Small dialogs used by pipeline callbacks.

* :class:`SkyMatchDialog`: port of the interactive part of ``Utils/fire_match_skies.pro``
  (choose the SKY exposure used for each science exposure when the sky model comes from a
  separate file). Returns ``{index_in_objs: sky_fitsfile}`` as
  :attr:`PipelineCallbacks.match_skies` expects; the default choice for each row is the SKY
  frame nearest in time (or the one already stored in ``SKYMODFILE``).
"""
from __future__ import annotations

import os

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


class SkyMatchDialog(QDialog):
    def __init__(self, objs, skies, parent=None):
        super().__init__(parent)
        self.setWindowTitle("fire_match_skies")
        self.objs, self.skies = list(objs), list(skies)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Choose the SKY exposure for each science exposure"))
        self.table = QTableWidget(len(self.objs), 4)
        self.table.setHorizontalHeaderLabels(["File", "Object", "Exp.", "Sky exposure"])
        self.table.verticalHeader().setVisible(False)
        labels = [f"{os.path.basename(s.fitsfile)}  {s.object}" for s in self.skies]
        self.combos: list[QComboBox] = []
        for i, r in enumerate(self.objs):
            self.table.setItem(i, 0, QTableWidgetItem(os.path.basename(r.fitsfile)))
            self.table.setItem(i, 1, QTableWidgetItem(r.object))
            self.table.setItem(i, 2, QTableWidgetItem(str(int(r.exptime))))
            cb = QComboBox()
            cb.addItems(labels)
            cb.setCurrentIndex(self.default_choice(r))
            self.table.setCellWidget(i, 3, cb)
            self.combos.append(cb)
        self.table.resizeColumnsToContents()
        lay.addWidget(self.table)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def default_choice(self, rec) -> int:
        stored = os.path.basename(str(rec.skymodfile).strip())
        for k, s in enumerate(self.skies):
            if stored and os.path.basename(s.fitsfile) == stored:
                return k
        if not self.skies:
            return -1
        return min(range(len(self.skies)), key=lambda k: abs(self.skies[k].jd - rec.jd))

    def matches(self) -> dict[int, str]:
        return {i: self.skies[cb.currentIndex()].fitsfile for i, cb in enumerate(self.combos)
                if cb.currentIndex() >= 0}

    @classmethod
    def ask(cls, objs, skies, parent=None) -> dict[int, str] | None:
        d = cls(objs, skies, parent)
        return d.matches() if d.exec() == QDialog.DialogCode.Accepted else None
