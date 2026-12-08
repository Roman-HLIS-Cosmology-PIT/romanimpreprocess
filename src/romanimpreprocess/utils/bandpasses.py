"""Bandpass utilities."""

import asdf
import galsim
import galsim.roman
import numpy as np
from solid_waffle.ice.response import get_relative_response


def sed_times_bandpass_weights(sed, sca, filter, version="latest", tol=1.0e-3):
    """Builds the SED * bandpass for an object and returns integration weights
    for the SED.

    Parameters
    ----------
    sed : galsim.SED
        The SED of the source.
    sca : int
        The SCA number.
    filter : str
        The filter name.
    version : str or int, optional
        What version of the bandpass to use.
    tol : float, optional
        Red/blue leak tolerance.

    Returns
    -------
    wls, wts : np.array of float
        The wavelengths (in microns) and weights of the integration points. The weights
        are normalized to sum to 1.

    """

    # filter alternative formats
    fg = filter

    # bandpasses: go in reverse order
    if version == "latest" or version == "20201130":
        bandpass = galsim.roman.getBandpasses()[fg]

    # now do the multiplication
    out = sed * bandpass

    # now turn profile into weights
    n1 = 42  # number of bins
    n2 = 50  # number of wavelengths per bin
    diw = 2.1 / (n1 * n2)
    invwl = np.linspace(0.4 + diw / 2.0, 2.5 - diw / 2.0, n1 * n2)[::-1]  # in inverse microns
    wl_nm = 1000.0 / invwl  # in nm
    photon_flux = np.zeros_like(wl_nm)
    trim = np.logical_and(wl_nm > out.blue_limit, wl_nm < out.red_limit)
    photon_flux[trim] = out(wl_nm[trim])
    photon_flux /= invwl**2  # proportional to photons per wavenumber per dA dt

    # extract bins
    flux = np.sum(photon_flux.reshape((n1, n2)), axis=1)
    flux_iwl = np.sum((invwl * photon_flux).reshape((n1, n2)), axis=1)

    choose = np.where(flux / np.mean(flux) > tol)
    wts = flux[choose]
    wls = wts / flux_iwl[choose]
    wts = wts / np.sum(wts)  # normalize

    return wls, wts


def ice_relative_response(
    reffile, mjd, sed, sca, filter, version="latest", tol=1.0e-3, resid_cut_scale=2.0, resid_cut_floor=0.005
):
    """Returns the relative response array.

    Parameters
    ----------
    reffile : str or asdf.AsdfFile
        The reference file as a path or ASDF file.
    mjd : float
        The timestamp for the file.
    sed : galsim.SED
        The SED of the source.
    sca : int
        The SCA number.
    filter : str
        The filter name.
    resid_cut_scale : float, optional
        The residual level (factor above the array median) where a pixel should be considered "bad".
    resid_cut_floor : float, optional
        The residual cut doesn't go below this level.
    version : str or int, optional
        What version of the bandpass to use.
    tol : float, optional
        Red/blue leak tolerance.

    Returns
    -------
    rel_response: np.array of float, shape=(4088, 4088)
        A 2D array of the relative response at that time.
    dq : np.array of uint8, shape=(4088, 4088)
        Ice data quality bits (0 = normal, 1 = flagged).

        - bit 0 : interpolated pixel
        - bits 1-7 : reserved

    """

    # get the weights
    wls, wts = sed_times_bandpass_weights(sed, sca, filter, version=version, tol=tol)

    rel_response = np.zeros((4088, 4088), dtype=np.float32)
    dq = np.zeros((4088, 4088), dtype=np.uint8)

    need_to_open = not isinstance(reffile, asdf.AsdfFile)
    try:
        # now get the asdf file
        if need_to_open:
            reffile = asdf.open(reffile)

        # loop over the wavelengths
        for j in range(len(wls)):
            drr, ddq = get_relative_response(
                reffile, mjd, wls[j], resid_cut_scale=resid_cut_scale, resid_cut_floor=resid_cut_floor
            )
            rel_response += drr * wts[j]
            dq |= ddq

    finally:
        # ensures in the event of an exception we close the file
        if need_to_open:
            reffile.close()

    return rel_response, dq
