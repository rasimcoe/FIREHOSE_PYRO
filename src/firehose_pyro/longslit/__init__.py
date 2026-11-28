"""FIRE low-dispersion (prism, "longslit") mode: port of IDL ``firehose_ld.pro`` and ``LowDispersion/``.

Plan and status: ``docs/LONGSLIT_PLAN.md``.

Orientation: the IDL LD routines apply ``reverse(transpose(.))`` to the ``fire_proc`` image, which
undoes ``fire_proc``'s rotation, so LD images are the **raw frame layout**: numpy ``[y, x]`` with
y (axis 0, IDL second index) along the dispersion and x (axis 1) across the slit
(:func:`firehose_pyro.longslit.slits.ld_orient`).
"""
