"""PyQt6 xtellcor panels (Phase 6): Qt ports of FIREHOSE's Spextool telluric widgets.

=====================================  ==========================================  =========================
IDL widget                             here                                        returns
=====================================  ==========================================  =========================
``fire_xtellcor``                      :class:`XtellcorPanel`                      ``XtellcorResult``
``xconkern``                           :class:`XconkernPanel`                      ``KernelChoice`` + kernel
``xscalelines``                        :class:`XscalelinesPanel`                   ``ScaleLines``
``fire_xfindshift``                    :class:`XfindshiftPanel`                    per-order shifts
``fire_xtellcor_finish``               :class:`FinishPanel`                        per-order shifts
``fire_telluric`` exposure chooser     :class:`ChooseTelluricsDialog`              chosen files
=====================================  ==========================================  =========================

:class:`TelluricInteractive` wires them into ``fire_telluric(interactive=...)`` (the main
window's ``telluric_interactive_hook``). All numerics come from :mod:`firehose_pyro.telluric`;
plots are matplotlib ``FigureCanvasQTAgg``. Each panel's Help lists its mouse/key bindings.
The panel classes are imported lazily (matplotlib is only loaded when a panel is used).
"""
from .hook import TelluricInteractive

_LAZY = {"XconkernPanel": "xconkern", "XfindshiftPanel": "xfindshift", "XscalelinesPanel": "xscalelines",
         "XtellcorPanel": "xtellcor", "FinishPanel": "xtellcor", "ChooseTelluricsDialog": "xtellcor"}

__all__ = ["TelluricInteractive", *_LAZY]


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(name)
