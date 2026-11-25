"""Run the wavelength-calibration port on every golden arc and summarize the agreement with IDL.

Usage: python scripts/wavecal_golden_survey.py <bundle dir (with raw/ and redux/)> <output .ecsv>
"""
import glob
import logging
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table

from firehose_pyro.echelle import wavecal as wc
from firehose_pyro.echelle.proc import proc
from firehose_pyro.validation.wavecal_golden import load_golden_arc, velocity_stats

logging.getLogger().setLevel(logging.ERROR)
G = sys.argv[1].rstrip('/') + '/'
OUT = sys.argv[2]
st = Table.read(G + 'redux/firestrct.fits')
lampof, scifor = {}, {}
for r in st:
    if str(r['EXPTYPE']).strip() == 'SCIENCE':
        n = str(r['FITSFILE']).strip()[5:9]
        if int(r['OH_CAL']) == 1:
            lampof[n] = 'OH'
        else:
            a = str(r['ARCS']).strip().split()[0][-4:] if str(r['ARCS']).strip() else None
            if a and a not in scifor:
                scifor[a] = n
rows = []
for f in sorted(glob.glob(G + 'redux/Arcs/ArcImg*.fits.gz')):
    n = os.path.basename(f)[6:10]
    lamp = lampof.get(n, 'ThAr')
    g = load_golden_arc(G + 'redux', n)
    img, sol = wc.fire_arc2(g.arcimg, g.piximg, g.orderimg, 31 - np.arange(21), lamp)
    tw = None
    if g.ohcorr:
        sky = proc(G + f'raw/fire_{scifor[n]}.fits').flux
        tw = wc.thar_tweak(img, sky, fits.getdata(G + 'redux/Flat/Orders_3010.fits', 0))
        img = np.where(g.orderimg > 0, tw.logwave, 0)
    vs = velocity_stats(img, np.where(g.orderimg > 0, g.idl_logwave, 0), g.orderimg)
    nsame = sum(np.array_equal(g.idl_sol.lines(i)[1], sol.lines(i)[1]) for i in range(21))
    same = [np.array_equal(g.idl_sol.lines(i)[1], sol.lines(i)[1]) for i in range(21)]
    dpix = max(float(np.max(np.abs(g.idl_sol.lines(i)[0] - sol.lines(i)[0])))
               if same[i] and sol.sv_nlin[i] else 0.0 for i in range(21))
    rr = [sol.fits[i].rms / max(g.idl_sol.fits[i].rms, 1e-6) for i in range(21)]
    rows.append(dict(arc=n, lamp=lamp, tweak_py=tw.medshift if tw else np.nan, tweak_idl=g.ohcorr or np.nan,
                     orders_same_lines=nsame, max_dpix=dpix, rms_ratio_min=min(rr), rms_ratio_max=max(rr),
                     dv_med=np.median([v[0] for v in vs.values()]), dv_p95_worst=max(v[1] for v in vs.values()),
                     dv_max_worst=max(v[2] for v in vs.values())))
    print(rows[-1], flush=True)
t = Table(rows)
t.write(OUT, overwrite=True)
print(t)
