"""PyQt6 GUI for FIREHOSE_PYRO: port of the IDL echelle GUI ``firehose.pro``.

All Qt code of the package lives here (CLAUDE.md rule 2): science modules never import
this package; the GUI drives them through their public functions and optional callbacks.
See ``docs/GUI_MAP.md`` for the widget-by-widget mapping from ``firehose.pro``.

Launch with the ``firehose`` command (``firehose_pyro.gui.app:main``).
"""
