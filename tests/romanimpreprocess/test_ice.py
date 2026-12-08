"""Ice import tests."""

import asdf
import galsim
import numpy as np
from romanimpreprocess.utils.bandpasses import ice_relative_response, sed_times_bandpass_weights


def test_weights():
    """Test for the bandpass weights."""

    wl0, wt0 = sed_times_bandpass_weights(galsim.SED("1.0", "nm", "fphotons"), 1, "W146", version="20201130")

    assert len(wl0) == 14
    assert 0.904 < wl0[0] < 0.906
    assert 2.014 < wl0[-1] < 2.015

    meanwl0 = np.sum(wt0 * wl0)
    assert 1.47 < meanwl0 < 1.475

    # dN/dlambda now is proportional to lambda instead of constant
    wl1, wt1 = sed_times_bandpass_weights(galsim.SED("wave", "nm", "fphotons"), 1, "W146", version="20201130")
    meanwl1 = np.sum(wt1 * wl1)

    assert 0.06 < meanwl1 - meanwl0 < 0.07

    assert 0.9999 < np.sum(wt0) < 1.0001
    assert 0.9999 < np.sum(wt1) < 1.0001


def _rtresponse(pth):
    """Relative response test."""

    nth = 11
    niwl = 46
    ny = nx = 32
    nt = 21

    tree = {
        "meta": {
            "chip": "WFI06",
            "from_file": "icefit-wfi06-test.fits",
            "PRIMARY": {
                "NSCA": 18,
                "NSPRPIX": 18 * 32**2,
                "NPERAXIS": 32,
                "NTSTAMP": nt,
                "NRESET": 0,
                "MJDINIT": 62000.0,
            },
            "RELRSP2": {
                "IWLMIN": 2.2,
                "IWLMAX": 0.4,
                "NIWL": niwl,
                "TKMIN": 0.0,
                "TKMAX": 0.3,
                "NTK": nth,
            },
        },
        "mjd": [62001.0 + 0.5 * x for x in range(nt)],
        "pars": np.zeros((8 + nt, ny * nx), dtype=np.float32),
        "reset_mjd": [],
        "RELRSP2": np.zeros((nth, niwl, ny, nx), dtype=np.float32),
        "RESID": np.full((ny, nx), 0.002, dtype=np.float32),
        "thickness": np.zeros((nt, ny, nx), dtype=np.float32),
    }

    # fill in information
    tree["pars"][8:] = np.outer(np.linspace(0, 0.2, nt), np.ones(ny * nx))
    tree["thickness"][...] = tree["pars"][8:].reshape((nt, ny, nx))
    for iy in range(ny):
        for ix in range(nx):
            for iw in range(niwl):
                tree["RELRSP2"][:, iw, iy, ix] = (
                    1.0
                    + 0.06 * np.sin(np.linspace(0, ix * 2.0 * np.pi / nx, nth))
                    + np.linspace(0, 0.25, nth) * ((iw + 0.5) / niwl) ** 2 * np.abs(1.0 - 2.0 * iy / ny)
                )

    # kill a super pixel
    tree["RESID"][7:9, 0] = 0.006

    if pth is not None:
        asdf.AsdfFile(tree).write_to(pth)
        with asdf.open(pth) as af:
            print(af.info(max_rows=None))

    rr, dq = ice_relative_response(
        (pth if pth is not None else asdf.AsdfFile(tree)),
        62005.3,
        galsim.SED("1.0", "nm", "fphotons"),
        6,
        "W146",
        version="20201130",
        tol=1.0e-3,
        resid_cut_scale=2.0,
        resid_cut_floor=0.005,
    )

    # check data quality
    dq_target = np.zeros((4088, 4088), dtype=np.uint8)
    dq_target[892:1148, :124] = 1
    assert np.all(dq == dq_target)

    # some comparisons to simple interpolation as a sanity check
    pts = []
    for ix, iy in [(17, 25), (0, 0), (31, 3), (5, 29)]:
        inresp = (tree["RELRSP2"][3, 34, iy, ix] + tree["RELRSP2"][3, 40, iy, ix]) / 2.0
        outresp = rr[128 * iy + 60, 128 * ix + 60]
        assert np.abs(inresp - outresp) < 0.003
        pts.append(outresp)
    assert 1.066 < np.mean(pts) < 1.072


def test_relative_response(tmp_path):
    """Relative response test driver."""

    _rtresponse(None)
    _rtresponse(str(tmp_path) + "/temp.asdf")
