"""Single point of contact between FIREHOSE_PYRO and PypeIt.

Science modules import PypeIt functionality **only** from here, never from
``pypeit`` directly. When PypeIt renames or moves something (it changes its
internal API between releases), only this file and the API test
(``tests/test_pypeit_api.py``) need updating.

Each name is annotated with the legacy IDL routine(s) it replaces.
Verified against PypeIt 3.0.0.
"""
# ruff: noqa: I001, F401   (imports are grouped by pipeline stage, and re-exported)
from __future__ import annotations

# --- spectrograph definition (detector, header keywords, BPM) ---------------
from pypeit.spectrographs.magellan_fire import (
    MagellanFIREEchelleSpectrograph,  # FIRE echelle mode
    MagellanFIRELONGSpectrograph,     # FIRE prism (longslit) mode
)

# --- robust statistics / fitting (idlutils djs_*, xidl x_fitrej/x_calcfit) ---
from pypeit.core.fitting import (
    PypeItFit,              # func_fit / traceset coefficients container
    robust_fit,             # x_fitrej, djs-style iterative polynomial/legendre fits
    robust_optimize,        # iterative rejection around an arbitrary model
    iterative_bspline_fit,  # bspline_iterfit
    polyfit2d_general,      # 2D polynomial surfaces (f_fit2darc, poly_fit2d)
)
from pypeit.core.bspline import BSpline, Knots  # bspline_fit / bspline_valu; Knots(full=) = bspline_bkpts output
from pypeit.core.pydl import (
    djs_reject,       # djs_reject
    djs_maskinterp,   # djs_maskinterp
    spheregroup,      # spheregroup (was C in idlutils)
)
from pypeit.utils import fast_running_median  # djs_median(width=) (was C)

# --- tracing (idlutils trace_crude / trace_fweight / trace_gweight, all C) ---
from pypeit.core.moment import moment1d  # trace_fweight/gweight, extract_asymbox2
from pypeit.core.trace import fit_trace, follow_centroid  # trace_crude + xy2traceset
from pypeit.edgetrace import EdgeTraceSet  # optional: full PypeIt edge tracing
from pypeit.slittrace import SlitTraceSet  # long_slits2mask / long_slits2x

# --- wavelength calibration (xidl x_fndpeaks, x_identify/long_autoid) ------
from pypeit.core.arc import detect_lines  # x_fndpeaks
from pypeit.core.wavecal.wvutils import arc_lines_from_spec
from pypeit.core.wavecal import autoid  # long_autoid, reidentify
from pypeit.core.tracewave import fit_tilts  # optional: PypeIt tilt model

# --- sky subtraction, object finding, extraction (LowRedux long_*) ---------
from pypeit.core.skysub import (
    global_skysub,             # long_skysub
    local_skysub_extract,      # long_skyoptimal + long_extract_optimal
    ech_local_skysub_extract,  # echelle variant
)
from pypeit.core.findobj_skymask import objs_in_slit, ech_objfind  # long_objfind
from pypeit.core.extract import extract_optimal, extract_boxcar  # x_extobjopt, extract_boxcar

# --- image processing ------------------------------------------------------
from pypeit.core.procimg import lacosmic  # psf_reject_cr / CR rejection

# --- wavelengths, heliocentric correction (astrolib, x_keckhelio) ----------
from pypeit.core.wave import airtovac, geomotion_correct

# --- coadding (optional backend for combine) ------------------------------
from pypeit.core.coadd import multi_combspec, ech_combspec

PYPEIT_TESTED_VERSION = "3.0.0"
