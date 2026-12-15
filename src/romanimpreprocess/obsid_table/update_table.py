import os
import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
from astropy.io import fits
from astropy.table import Table, unique, vstack
from astroquery.mast import MastMissions

import romanimpreprocess

from .make_obstable_row import make_obstable_row

# Download command; shouldn't need to mess with this except for unit tests.
_dlcommand = [subprocess.run]


def update_table(obsid_table, exp_start, exp_end, tempdir=None):
    """Builds and/or adds to the observation ID table.

    Parameters
    ----------
    obsid_table : str
        File path for FITS table to create and/or add exposures to.
    exp_start, exp_end : str
        Beginning and end of time range for exposure search (ISO time format).
    tempdir : str, optional
        Temporary directory for downloaded files.

    Returns
    -------
    astropy.table.Table
        The observation table of all exposures.
    """

    # check to see if the obsid table exists, if not, create it
    if os.path.isfile(obsid_table):
        with fits.open(obsid_table) as hdul:
            print("Opening obsid table...")
            header = fits.PrimaryHDU(header=hdul[0].header)
            table = Table(hdul[1].data)
    else:
        print("Creating obsid table...")
        header = fits.PrimaryHDU()
        table = None

    # update header with information
    nkey = 1
    while f"DT{nkey:06d}" in header.header:
        nkey += 1
    header.header[f"DT{nkey:06d}"] = datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="milliseconds")
    header.header[f"VE{nkey:06d}"] = romanimpreprocess.__version__

    # assign mastmissions object to roman
    missions = MastMissions(mission="roman")
    # retrieve the data using token
    token = os.getenv("MAST_API_TOKEN")
    missions.login(token=token)

    # search criteria - checking a exposure time range for WFI01
    col = ["exposure_start_time", "exposure_end_time", "detector"]
    # search specifically for values that fit within the range
    search = {"detector": "WFI01", "exposure_start_time": f">{exp_start}", "exposure_end_time": f"<{exp_end}"}
    # query the column criteria
    results = missions.query_criteria(**search, select_cols=col)

    # create the list of exposures to add to the obsid table
    exposures = missions.get_unique_product_list(results)
    # filter it out to be only the wcs files
    wcs_files = missions.filter_products(exposures, file_suffix="_wcs")

    # assign the base of file to download and directory to put downloaded files
    base = "https://mast.stsci.edu/search/roman_wfi/api/v0.1/retrieve_product?product_name="
    if tempdir is None:
        tempdir = "."

    new_rows = []
    count = 1
    for x in wcs_files:  # looping over all the files
        print(f"Downloading {count}/{len(wcs_files)} wcs files...")
        uri = x["uri"]
        uri2 = "%2F".join(uri.split("/"))
        proc = [
            "curl",
            "-H",
            os.path.expandvars("Authorization: token $MAST_API_TOKEN"),
            "-L",
            "-X",
            "GET",
            (base + uri2),
            "--compressed",
            "--output",
            f"{tempdir}/wcsfile.asdf",
            "--create-dirs",
        ]
        _dlcommand[0](proc, capture_output=True, text=True)

        # download the file to open it
        new_rows.append(make_obstable_row(f"{tempdir}/wcsfile.asdf"))
        count += 1

    # add all the unique new rows to the table, or initialize the table
    table = unique(vstack([table, Table(rows=new_rows)])) if table is not None else Table(rows=new_rows)
    table.sort("date")
    dt = table["date"][1:] - table["date"][:-1]
    if np.amin(dt) < 3.16 / 86400.0:
        raise ValueError("Observations less than 1 read apart.")

    # save the table to the fits file
    fits.HDUList([header, fits.table_to_hdu(table)]).writeto(obsid_table, overwrite=True)
    return table


# use case to show that the function itself workds
if __name__ == "__main__":  # pragma: no cover
    # run the function and print
    tempdir = sys.argv[4] if len(sys.argv) > 4 else None
    print(update_table(sys.argv[1], sys.argv[2], sys.argv[3], tempdir=tempdir))
