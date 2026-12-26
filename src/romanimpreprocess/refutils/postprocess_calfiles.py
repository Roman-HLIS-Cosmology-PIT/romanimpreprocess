"""This script makes a p-flat and saturation file from a linearitylegendre file,
correcting for ice relative response on the detector.
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import asdf
import numpy as np
import yaml
from astropy.io import fits
from solid_waffle.ice.response import get_relative_response_led

from romanimpreprocess.pars import g_ideal  # get the ideal gain
from romanimpreprocess.utils import ipc_linearity


def postprocess(infile, sca, readpatternname, ice_file=None, mjd=None, led_band=None):
    """Postprocess script for reference file build.

    Parameters
    ----------
    infile : str
        The input linearitylegendre ASDF file. Must have associated gain and pflat.
    sca : int
        Which chip is this for? (1-18)
    readpatternname : str
        Name of the read pattern.
    ice_file : str, optional
        Path to the ice reference ASDF file. If not provided, skips the ice correction
        (this is mostly useful for de-bugging; we plan to always include the correction
        when running the pipeline).
    mjd : float, optional
        The MJD timestamp of the flat observation. If not given, pulls this information
        from the metadata in `infile`.
    led_band : int, optional
        The LED band index (1 = bluest, 6 = reddest). If not given, pulls this information
        from the metadata in `infile`.

    Returns
    -------
    None
    """

    file_dir = str(Path(infile).resolve().parent)
    gain = infile.replace("_linearitylegendre_", "_gain_")
    outfile_flat = infile.replace("_linearitylegendre_", "_pflat_")

    with asdf.open(infile) as f:
        with asdf.open(gain) as g:
            k = 0  # which index to use for the P-flat
            pflat = f["roman"]["pflat"][0, :, :]
            use_mjd = mjd if mjd is not None else np.mean(f["roman"]["meta"]["mjd"][k])
            use_led_band = led_band if led_band is not None else f["roman"]["meta"]["rcs_led"][k]

            # 1. Normalize pflat by an overall constant over the focal plane (median)
            pflat_constant = np.median(pflat)
            pflat /= pflat_constant

            """This scaling will be replaced in the future
            when we have a measurement of the L-flat.
            """
            pflat *= g_ideal / np.median(g["roman"]["data"])

            # 2. Compute and divide out the relative response due to detector ice
            if ice_file is not None:
                with asdf.open(ice_file) as ice_tree:
                    rel_response, ice_dq = get_relative_response_led(ice_tree, use_mjd, use_led_band)

            # interpolated ice is probably OK, so we won't propagate the dq flags

            # Divide out the ice relative response pixel by pixel
            pflat /= rel_response

    # clip and flag outliers -- usually low response
    dq = np.zeros(np.shape(pflat), dtype=np.uint32)
    dq |= np.where(pflat < 0.01, 1, 0).astype(np.uint32)
    dq |= np.where(pflat > 1.99, 1, 0).astype(np.uint32)

    # Include flagged pixels from ice data quality
    dq |= ice_dq.astype(np.uint32)

    pflat = np.clip(pflat, 0.01, 1.99)

    tree = {
        "roman": {
            "meta": {
                "author": "postprocess_calfiles.py",
                "description": "postprocess_calfiles.py with ice relative response correction",
                "instrument": {"detector": f"WFI{sca:02d}", "name": "WFI"},
                "origin": "PIT - romanimpreprocess",
                "date": datetime.now(UTC).isoformat(),
                "pedigree": "DUMMY",
                "reftype": "PFLAT",
                "telescope": "ROMAN",
                "useafter": "!time/time-1.2.0 2020-01-01T00:00:00.000",
            },
            "data": pflat.astype(np.float32),
            "dq": dq,
        },
        "notes": {"src": infile, "ice_file": ice_file, "mjd": mjd, "led_band": led_band},
    }

    asdf.AsdfFile(tree).write_to(outfile_flat)

    # tell the user about the key information
    print("Pflat quality -->", np.count_nonzero(dq[4:-4, 4:-4]), "science pixels flagged.")
    print("deciles -->", [np.round(np.percentile(pflat, 10 * i), 5) for i in range(1, 10)])

    # saturation

    outfile_sat = infile.replace("_linearitylegendre_", "_saturation_")

    with asdf.open(infile) as f:
        Smax = np.clip(f["roman"]["Smax"], 1, 65535).astype(np.float32)
        dq = np.where(f["roman"]["Smax"] > f["roman"]["Sref"], 0, 1).astype(np.uint32)

    tree = {
        "roman": {
            "meta": {
                "author": "postprocess_calfiles.py",
                "description": "postprocess_calfiles.py",
                "instrument": {"detector": f"WFI{sca:02d}", "name": "WFI"},
                "origin": "PIT - romanimpreprocess",
                "date": datetime.now(UTC).isoformat(),
                "pedigree": "DUMMY",
                "reftype": "SATURATION",
                "telescope": "ROMAN",
                "useafter": "!time/time-1.2.0 2020-01-01T00:00:00.000",
            },
            "data": Smax - 1,
            "dq": dq,
        },
        "notes": {"src": infile},
    }

    # tell the user about saturation
    print("saturation deciles -->", [np.percentile(tree["roman"]["data"], 10 * i) for i in range(1, 10)])

    asdf.AsdfFile(tree).write_to(outfile_sat)

    # now work on the bias correction.
    # this is the dark image minus what you get by running the dark current forward in time.
    # It could be handled in the simulation, but is easiest to do here to save time.

    # get time per frame in seconds
    with open(f"{file_dir}/linearity_pars_{sca:02d}.json") as f:
        lpars = json.load(f)
    tframe = 3.04
    if "TFRAME" in lpars:
        tframe = float(lpars["TFRAME"])
    bframe = 1
    if "BIAS" in lpars:
        if "SLICE" in lpars["BIAS"]:
            bframe = int(lpars["BIAS"]["SLICE"])

    # get read pattern
    with open("settings_" + readpatternname + ".yaml") as f:
        readpattern = yaml.safe_load(f)["READS"]
        ngrp = len(readpattern) // 2

    nb = 4
    with asdf.open(infile.replace("_linearitylegendre_", "_dark_")) as fd:
        # get the predicted dark
        dark = (
            fd["roman"]["dark_slope"][nb:-nb, nb:-nb] * tframe
        )  # reference pixels trimmed, converted to DN/frame
        (ny, nx) = np.shape(dark)
        Sdark_predicted = np.zeros((ngrp, ny, nx), dtype=np.float32)
        xref = (int(readpattern[2 * bframe]) + int(readpattern[2 * bframe + 1]) - 1) / 2.0
        print("-----", xref)
        for j in range(ngrp):
            fr1 = int(readpattern[2 * j])
            fr2 = int(readpattern[2 * j + 1])
            print("::", j, fr1, fr2)
            for x in range(fr1, fr2):
                signal, _ = ipc_linearity.invlinearity(dark * (x - xref), infile, origin=(nb, nb))
                Sdark_predicted[j, :, :] += signal
            Sdark_predicted[j, :, :] /= float(fr2 - fr1)
        del dark

        # now get the true dark
        bias_corr = fd["roman"]["data"][:, nb:-nb, nb:-nb] - Sdark_predicted

        print("-->")
        print(fd["roman"]["data"][:, nb:-nb, nb:-nb][:, :4, :4])
        print("-->")
        print(Sdark_predicted[:, :4, :4])

    # now save this
    outfile_biascorr = infile.replace("_linearitylegendre_", "_biascorr_")
    tree = {
        "roman": {
            "meta": {
                "author": "postprocess_calfiles.py",
                "description": "postprocess_calfiles.py",
                "instrument": {"detector": f"WFI{sca:02d}", "name": "WFI"},
                "origin": "PIT - romanimpreprocess",
                "date": datetime.now(UTC).isoformat(),
                "pedigree": "DUMMY",
                "reftype": "BIASCORR",
                "telescope": "ROMAN",
                "useafter": "!time/time-1.2.0 2020-01-01T00:00:00.000",
            },
            "data": bias_corr.astype(np.float32),
            "t0": tframe * xref,
            "t0_comment": "number of seconds after reset used to define Sref, corresponding to 0 DN_lin",
        }
    }
    asdf.AsdfFile(tree).write_to(outfile_biascorr)

    B = np.zeros((2 * ngrp, 4088, 4088), dtype=np.float32)
    B[:ngrp, :, :] = bias_corr
    B[ngrp:, :, :] = Sdark_predicted
    fits.PrimaryHDU(B).writeto(outfile_biascorr[:-5] + "_asdf_to.fits", overwrite=True)


if __name__ == "__main__":  # pragma: no cover
    infile = sys.argv[1]
    sca = int(sys.argv[2])
    readpatternname = sys.argv[3]
    ice_file = sys.argv[4] if len(sys.argv) > 4 else None
    mjd = float(sys.argv[5]) if len(sys.argv) > 5 else None
    led_band = int(sys.argv[6]) if len(sys.argv) > 6 else None

    postprocess(infile, sca, readpatternname, ice_file, mjd, led_band)
