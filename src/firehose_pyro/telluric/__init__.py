"""Telluric correction: faithful, headless port of FIREHOSE's customised Spextool xtellcor.

Modules (IDL sources in ``Spextool/pro`` and ``Flux`` of the legacy repo):

* :mod:`.fire_telluric` -- ``Flux/fire_telluric.pro`` driver, ``Flux/fire_stdcombine.pro``;
* :mod:`.xtellcor` -- ``fire_xtellcor.pro`` / ``fire_xtellcor_finish.pro`` flow and writers;
* :mod:`.kernel` -- ``xconkern.pro``, ``vegacorr.pro``, ``vegaconv.pro``, ``instrprof.pro``;
* :mod:`.scalelines` -- ``xscalelines.pro``;
* :mod:`.tellspec` -- ``telluric.pro``;
* :mod:`.shift` -- ``fire_xfindshift.pro``;
* :mod:`.io` -- ``readspec_jjb.pro``, ``fire_readspec.pro``, product headers;
* :mod:`.vega` -- packaged Vega model / atmosphere / H I lines;
* :mod:`._numerics` -- the IDL/astrolib/Spextool numerical helpers.

Every interactive choice of the IDL widgets is an explicit argument (IDL default) or an
optional callback, so the Phase 6 Qt panels can drive these functions; nothing here imports Qt.
"""

from firehose_pyro.telluric.fire_telluric import fire_telluric

__all__ = ["fire_telluric"]
