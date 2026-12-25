"""Tools for inspecting reference files and applications."""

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


def simple_extract_lcds(exposure_file, linearity_file, samples=None):
    """Minimal tool to extract a linearized CDS.

    This does a linearity correction and synthetic CDS, but no further processing. So to take an input
    field file ``in.asdf`` and linearity file ``linearity.asdf``, and make the linearized DN image
    ``out.fits``, you can use:

    .. code-block: python

        from astropy.io import fits
        from romanimpreprocess.utils.inspection import simple_extract_flat
        fits.PrimaryHDU(simple_extract_flat("in.asdf", "linearity.asdf")[0]).writeto("out.fits")

    Parameters
    ----------
    exposure_file : str
        The name of the exposure file.
    linearity_file : str
        The linearity reference file.
    samples : (int, int), optional
        Which resultants to use from the data array; the default is (0, -1)
        (first and last; note these are from the data array, so "0" is the first
        resultant after the reset-read).

    Returns
    -------
    arr, dq : np.ndarray
        2D synthetic CDS image (`arr`) and data quality array (`dq`) in linearized DN.
    """

    if samples is None:
        samples = (0, -1)  # default is first & last

    # read the two data slices
    with asdf.open(exposure_file) as af:
        if "data_encoding_offset" in af["roman"]["meta"]["instrument"]:
            dec = (
                np.int32(0)
                if af["roman"]["meta"]["instrument"].get("l1_data_encoding_offset_removed", False)
                else af["roman"]["meta"]["instrument"]["data_encoding_offset"]
            )
            _offset = (
                np.int32(0)
                if af["roman"]["meta"]["instrument"].get("l1_reference_read_added", False)
                else (af["roman"]["reference_read"].astype(np.int32) - dec)
            )
        else:
            _offset = 0
        data1 = af["roman"]["data"][samples[0]].astype(np.int32) + _offset
        data2 = af["roman"]["data"][samples[1]].astype(np.int32) + _offset

    # now the linearity correction
    Slin1, _ = linearity(data1, linearity_file)
    Slin2, dq = linearity(data2, linearity_file)
    arr = Slin2 - Slin1
    return arr, dq
