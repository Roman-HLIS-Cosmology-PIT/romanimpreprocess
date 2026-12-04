import os
import sys
import subprocess

from astroquery.mast import MastMissions
from astropy.io import fits
from astropy.table import Table, vstack

from make_obstable import make_obstable_row

# Download command; shouldn't need to mess with this except for unit tests.
_dlcommand = [subprocess.run]

def update_table(obsid_table, exp_start, exp_end):
    """Builds and/or adds to the observation ID table.

    Parameters
    ----------
    obsid_table : 
        FITS table to create and/or add exposures to.

    exp_start:
        Beginning of time range for exposure search.

    exp_end: 
        End of the time range for exposure search.

    Returns
    -------
    FITS table
        The observation table of all exposures. 

    """
    # lines that check to see if the obsid table exists, if not, create it
    if os.path.isfile(obsid_table):
        with fits.open(obsid_table) as hdul:
            print("Opening obsid table...")
            header = fits.PrimaryHDU(header = hdul[0].header)
            table = Table(hdul[1].data)
    else:
        print('Creating obsid table...')
        primary = fits.PrimaryHDU()
        table = None
        # need to add these as necessary/relevant
        # primary.header[''] = 

    # assign mastmissions object to roman
    missions = MastMissions(mission='roman')
    # retrieve the data using token
    token = os.getenv("MAST_API_TOKEN")    
    missions.login(token=token)

    # search criteria - checking a exposure time range for WFI01
    col = ['exposure_start_time', 'exposure_end_time', 'detector']
    # search specifically for values that fit within the range 
    search = {'detector': 'WFI01', 
              'exposure_start_time': f'>{exp_start}', 
              'exposure_end_time': f'<{exp_end}'}
    # now query the column criteria
    results = missions.query_criteria(
       **search, 
       select_cols = col)

    # create the list of exposures to add to the obsid table
    exposures = missions.get_unique_product_list(results)
    # filter it out to be only the wcs files
    wcs_files = missions.filter_products(exposures, file_suffix='_wcs')
    
    base = "https://mast.stsci.edu/search/roman_wfi/api/v0.1/retrieve_product?product_name=" # not sure if this is correct or not? 
    tempdir = 'download_wcs'

    new_rows = []
    count=1
    for x in wcs_files: # looping over all the files
        print(f"Downloading {count}/{len(wcs_files)}")
        uri = x['uri']
        uri2 = "%2F".join(uri.split("/"))
        proc = [
            "curl", 
            "-H",
            os.path.expandvars("Authorization: token $MAST_API_TOKEN"),
            "-L",
            "-X",
            "GET",
            (
                base+uri2
            ),
            "--compressed",
            "--output",
            f"{tempdir}/wcsfile.asdf",
            "--create-dirs"
        ]
        # print(proc)
        _dlcommand[0](proc, capture_output=True, text=True)
        
        new_rows.append(make_obstable_row(f"{tempdir}/wcsfile.asdf"))
        count += 1

    # # create a list of new rows
    # new_rows = [make_obstable_row(base+uri) for uri in wcs_files['uri']]
    # add all the new rows to the table
    table = vstack([table, new_rows]) if table is not None else new_rows

    fits.HDUList([header, fits.table_to_hdu(table)]).writeto(obsid_table, overwrite=True)
    return

# use case to show that the function itself workds
if __name__ == "__main__":
    # run the function and print
    print(update_table(sys.argv[1], sys.argv[2], sys.argv[3]))
