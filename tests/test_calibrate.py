"""Sequencing of the end-to-end calibration (no data needed)."""
from firehose_pyro.echelle.calibrate import arc_jobs
from firehose_pyro.io.firestrct import FireRecord, FireStruct


def _fs():
    recs = [FireRecord(fitsfile="fire_3023.fits", exptype="SCIENCE", oh_cal=1, arcs="3026", tarcs="3029"),
            FireRecord(fitsfile="fire_3024.fits", exptype="SCIENCE", oh_cal=1, arcs="3026", tarcs="3029"),
            FireRecord(fitsfile="fire_3026.fits", exptype="ARC"),
            FireRecord(fitsfile="fire_3027.fits", exptype="TELL", arcs="3029"),
            FireRecord(fitsfile="fire_3030.fits", exptype="SCIENCE", oh_cal=0, arcs="3033", tarcs="3036", use=0)]
    return FireStruct(recs)


def test_arc_jobs_oh_from_struct():
    jobs = arc_jobs(_fs(), "/raw", oh_from_struct=True)
    assert [(j.name, j.lamp, j.tweak_with) for j in jobs] == [("3023", "OH", None), ("3029", "ThAr", None),
                                                              ("3024", "OH", None)]
    assert jobs[0].arcraw == "/raw/fire_3023.fits"


def test_arc_jobs_source_default_forces_thar_with_tweak():
    # fire_pipe @ 650b720 sets OH_cal = 0 for every exposure: ThAr arc + fire_thar_tweak with the first frame
    jobs = arc_jobs(_fs(), "/raw", oh_from_struct=False)
    assert [(j.name, j.lamp) for j in jobs] == [("3026", "ThAr"), ("3029", "ThAr")]
    assert jobs[0].tweak_with == "/raw/fire_3023.fits" and jobs[1].tweak_with is None
    assert [j.name for j in arc_jobs(_fs(), "/raw", frames=["fire_3024.fits"], oh_from_struct=True)] == ["3024", "3029"]
