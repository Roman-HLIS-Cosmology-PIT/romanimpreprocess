"""Tools for inspecting reference files."""

import asdf
import numpy as np

from .ipc_linearity import linearity


def linearity_corrections(linearity_file, delta_signal_target):
    """Computes ratios at the target delta signal levels.

    Parameters
    ----------
    linearity_file : str
        ASDF file with linearity data.
    delta_signal_target : np.array of float
        The signal levels above reference to compute.

    Returns
    -------
    out : np.array of float
        A 3D array of the linearity correction, defined by::

            (S_lin(S_ref + delta_signal_target[i]) - S_lin(S_ref)) / delta_signal_target[i]

        The first axis is the level (index ``i`` in `delta_signal_target`); and then the 2
        other axes are pixel y and x.
    dq : np.array of uint32
        The 2D data quality array (OR among all signal levels tested).

    """

    # this shouldn't happen, but we want to be generous in what we accept
    if isinstance(delta_signal_target, int | float):
        delta_signal_target = np.array([delta_signal_target], dtype=np.float32)
    delta_signal_target = np.array(delta_signal_target).ravel()

    # build the array
    nlevel = len(delta_signal_target)
    with asdf.open(linearity_file) as F:
        S_ref = np.copy(F["roman"]["Sref"])
        (ny, nx) = np.shape(S_ref)
    out = np.zeros((nlevel, ny, nx), dtype=np.float32)

    Slin_base, dq = linearity(S_ref, linearity_file)  # compute just once

    for i in range(nlevel):
        if delta_signal_target[i] != 0:
            temp, ddq = linearity(S_ref + delta_signal_target[i], linearity_file)
            out[i, :, :] = (temp - Slin_base) / delta_signal_target[i]
            dq |= ddq
        else:
            # need a derivative
            ds = 40.0  # choose something comparable to reset noise

            temp, ddq = linearity(S_ref - 2 * ds, linearity_file)
            out[i, :, :] += (1.0 / 12.0 / ds) * temp
            dq |= ddq

            temp, ddq = linearity(S_ref - ds, linearity_file)
            out[i, :, :] += (-2.0 / 3.0 / ds) * temp
            dq |= ddq

            temp, ddq = linearity(S_ref + ds, linearity_file)
            out[i, :, :] += (2.0 / 3.0 / ds) * temp
            dq |= ddq

            temp, ddq = linearity(S_ref + 2 * ds, linearity_file)
            out[i, :, :] += (-1.0 / 12.0 / ds) * temp
            dq |= ddq

    return out, dq
