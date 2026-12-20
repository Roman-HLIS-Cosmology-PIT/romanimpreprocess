"""Script to display some information about an L1 ASDF file."""

import sys

import asdf
import numpy as np


def getdata(fn):
    """Get basic data on a file.

    This is intended mainly as a quick diagnostic, rather than an analysis tool.

    Parameters
    ----------
    fn : str
        An L1 ASDF file name.

    Returns
    -------
    str
        The file name, median illumination, and ACS information.
    """

    out = f"{sys.argv[1]}\n"

    with asdf.open(sys.argv[1]) as a:
        d = a["roman"]["data"].astype(np.float32)
        t = np.array(a["roman"]["meta"]["exposure"]["read_pattern"]).ravel()

        out += f"reads {t}\n"
        dframe = (d[-1] - d[0]) / (t[-1] - t[0])
        out += f"median slope {np.nanmedian(dframe)} DN/frame\n"
        out += f"rcs = {a["roman"]["meta"]["rcs"]}\n"

    return out


if __name__ == "__main__":  # pragma: no cover
    print(getdata(sys.argv[1]))
