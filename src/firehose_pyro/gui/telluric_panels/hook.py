"""The main window's ``telluric_interactive_hook``: the Qt panels behind ``fire_telluric(interactive=)``.

``fire_telluric`` runs on the worker thread; every panel is opened on the GUI thread through
:class:`firehose_pyro.gui.worker.GuiBridge` (blocking until the panel closes), so the science
code stays Qt-free and the worker just waits for the user's choices.
"""
from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtWidgets import QDialog


class TelluricInteractive:
    """Implements the ``interactive`` protocol of :func:`firehose_pyro.telluric.fire_telluric.fire_telluric`.

    ``parent``: parent widget of the panels; ``bridge``: a ``GuiBridge`` (``None``: call directly,
    i.e. when already on the GUI thread). ``dialog_driver`` (tests) is handed to the main panels.
    """

    def __init__(self, parent=None, bridge=None, dialog_driver: Callable | None = None, fix_idl_bugs: bool = True):
        self.fix_idl_bugs = fix_idl_bugs     # False (--idl2019): panels default to the IDL behaviour
        self.parent = parent
        self.bridge = bridge
        self.dialog_driver = dialog_driver
        self.last_panel = None

    def _call(self, fn, *args, **kwargs):
        if self.bridge is None:
            return fn(*args, **kwargs)
        return self.bridge.call(fn, *args, **kwargs)

    def _run(self, dlg) -> bool:
        self.last_panel = dlg
        if self.dialog_driver is not None:
            dlg.dialog_driver = self.dialog_driver
            return bool(self.dialog_driver(dlg))
        return dlg.exec() == QDialog.DialogCode.Accepted

    # ------------------------------------------------------------------ protocol
    def choose_tellurics(self, telobjs):
        from .xtellcor import ChooseTelluricsDialog

        def run():
            dlg = ChooseTelluricsDialog(telobjs, self.parent)
            return dlg.selected() if self._run(dlg) else None
        return self._call(run)

    def xtellcor(self, std, obj, bmag, vmag, kernel_choice=None, scale_edit=None, shifts=None, stdfile="",
                 objfile="", name=None, outname=""):
        from .xtellcor import XtellcorPanel

        def run():
            dlg = XtellcorPanel(stdfile, objfile, bmag, vmag, std=std, obj=obj, kernel_choice=kernel_choice,
                                scale_edit=scale_edit, shifts=shifts, name=name, outname=outname, parent=self.parent,
                                fix_idl_bugs=self.fix_idl_bugs)
            return dlg.xt_result if self._run(dlg) else None
        return self._call(run)

    def finish_shifts(self, tellspec_file, obj, shifts=None, objfile="", name=None):
        from .xtellcor import FinishPanel

        def run():
            dlg = FinishPanel(tellspec_file, objfile, obj=obj, shifts=shifts, name=name, parent=self.parent,
                              fix_idl_bugs=self.fix_idl_bugs)
            return dlg.shifts if self._run(dlg) else None
        return self._call(run)
