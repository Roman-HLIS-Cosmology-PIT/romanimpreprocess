"""Test for reference file scripts."""

import copy
import json
import os
import subprocess

import numpy as np
import pytest
from romanimpreprocess.refutils import write_reffile_scripts

# test this with a particular configuration
CFG_YAML = """---
ACCOUNT: HAHAHATHISISNTAREALHPCACCOUNT
TAG: COM261218
READ_PATTERN:
  NAME: IM_107_8_S_V2
  READS: [0, 1, 1, 2, 2, 4, 4, 10, 10, 18, 26, 32, 32, 34, 34, 35]
DIRS:
  TARGET: ***1
  STAGING: ***2
DATA:
  CORRELATION_FLATS:
    - - r0102701022001007001_0001-0005
    - - r0102701022001008001_0001-0005
    - - r0102701023001007001_0001-0005
    - - r0102701023001008001_0001-0005
  CORRELATION_DARKS:
    - - r0102701023001001001_0001-0005
    - - r0102701023001001001_0006-0010
    - - r0102701023001002001_0001-0005
    - - r0102701023001002001_0006-0010
  LINEARITY_FLATS:
    - - r0101101010001001001_0001-0005
      - r0101101010001002001_0001-0005
    - - r0102501011001008001_0007-0009
    - - r0102501017001008001_0007-0009
    - - r0102501011001014001_0010-0012
    - - r0102501017001014001_0010-0012
SOLID_WAFFLE: |
  # DETECTOR, LIGHT, DARK, and OUTPUT are written by the Python script
  FORMAT: 1
  CHAR: Advanced 1 3 3 bfe
  TIMEREF: 1
  NBIN: 32 32
  FULLNL: True True True
  NLPOLY: 4 2 14
  IPCSUB: True
  TIME: 2 7 8 13
  HOTPIX: 1000 2000 0.1 0.1
# Linearity parameters
P_ORDER: 8  # linearity fit order
SLOPECUT: 0.50
...
"""

EXPECTED_JSON = {
    "SCA": 6,
    "RAMPS": [
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat001_001.fits",
            "START": 1,
            "NRAMP": 5,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat002_001.fits",
            "START": 1,
            "NRAMP": 5,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat003_001.fits",
            "START": 1,
            "NRAMP": 5,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat004_001.fits",
            "START": 1,
            "NRAMP": 5,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat005_001.fits",
            "START": 1,
            "NRAMP": 10,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat006_001.fits",
            "START": 1,
            "NRAMP": 3,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat007_001.fits",
            "START": 1,
            "NRAMP": 3,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat008_001.fits",
            "START": 1,
            "NRAMP": 3,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Flat009_001.fits",
            "START": 1,
            "NRAMP": 3,
            "TSTART": 3,
        },
        {
            "FORMAT": 1,
            "FILE": "staging/indata/99999999_SCA06_Noise_001.fits",
            "START": 1,
            "NRAMP": 20,
            "TSTART": 3,
        },
    ],
    "DARK": -1,
    "TFRAME": 3.16247,
    "P_ORDER": 8,
    "OUTPUT": "target/06/roman_wfi_linearitylegendre_COM261218_SCA06.asdf",
    "SIGN": 1,
    "SLOPECUT": 0.5,
    "BIAS": {
        "FILE": "target/06/roman_wfi_dark_COM261218_SCA06.asdf",
        "PATH": ["roman", "data"],
        "SLICE": 1,
    },
    "NEGATIVEPAD": 500,
}

EXPECTED_CONFIG = """# Header written by Python
DETECTOR: WFI12
LIGHT:
    indata/r0102701022001008001_0001_wfi12_dark_uncal_asdf_to.fits
    indata/r0102701022001008001_0002_wfi12_dark_uncal_asdf_to.fits
    indata/r0102701022001008001_0003_wfi12_dark_uncal_asdf_to.fits
    indata/r0102701022001008001_0004_wfi12_dark_uncal_asdf_to.fits
    indata/r0102701022001008001_0005_wfi12_dark_uncal_asdf_to.fits
DARK:
    indata/r0102701023001001001_0006_wfi12_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0007_wfi12_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0008_wfi12_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0009_wfi12_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0010_wfi12_dark_uncal_asdf_to.fits
OUTPUT: {0:s}/target/12/sw-SCA12-P001

# below is passed from the reference file config
# DETECTOR, LIGHT, DARK, and OUTPUT are written by the Python script
FORMAT: 1
CHAR: Advanced 1 3 3 bfe
TIMEREF: 1
NBIN: 32 32
FULLNL: True True True
NLPOLY: 4 2 14
IPCSUB: True
TIME: 2 7 8 13
HOTPIX: 1000 2000 0.1 0.1
"""


def test_writescripts(tmp_path):
    """Test for whether we can write the script correctly."""

    tmp_path = str(tmp_path)
    with open(tmp_path + "/test_config.yaml", "w") as f:
        f.write(CFG_YAML.replace("***1", tmp_path + "/target").replace("***2", tmp_path + "/staging"))
    # Did the substitutions work?
    with open(tmp_path + "/test_config.yaml") as f:
        for x in f.readlines():
            assert "***" not in x
    write_reffile_scripts.writescripts(tmp_path + "/test_config.yaml", tmp_path + "/testing")

    # Now check that everything that is supposed to exist is here.
    assert os.path.exists(tmp_path + "/testing/dl.pl")
    assert os.path.exists(tmp_path + "/testing/linearity.pl")
    assert os.path.exists(tmp_path + "/testing/reference_file_build.job")
    for grp in range(4):
        for chip in range(1, 19):
            assert os.path.exists(tmp_path + f"/testing/config{grp:03d}_{chip:02d}.txt")

    # check the config
    cfgfile = ""
    with open(tmp_path + "/testing/config001_12.txt") as f:
        for x in f.readlines():
            cfgfile += x
    assert cfgfile == EXPECTED_CONFIG.format(tmp_path)

    # check that we can build an input JSON file without an error
    jsonfile = subprocess.run(
        ["perl", tmp_path + "/testing/linearity.pl", "06", tmp_path + "/staging/indata"], capture_output=True
    )
    assert not jsonfile.returncode
    jd = json.loads("".join([chr(b) for b in list(jsonfile.stdout)]))
    expected_json = copy.deepcopy(EXPECTED_JSON)
    for i in range(10):
        expected_json["RAMPS"][i]["FILE"] = tmp_path + "/" + expected_json["RAMPS"][i]["FILE"]
    expected_json["OUTPUT"] = tmp_path + "/" + expected_json["OUTPUT"]
    expected_json["BIAS"]["FILE"] = tmp_path + "/" + expected_json["BIAS"]["FILE"]
    for x in ["TFRAME", "SLOPECUT"]:
        # check and replace floating point values so it is OK if they don't quite agree
        assert np.abs(expected_json[x] - jd[x]) < 1.0e-7
        expected_json[x] = jd[x]
    assert jd == expected_json

    # now the download script (with the fictitious SCA 19 so this part doesn't actually download from MAST)
    dl = subprocess.run(["perl", tmp_path + "/testing/dl.pl", "19"], capture_output=True)
    assert dl.returncode == 74
    dl = "".join([chr(b) for b in list(dl.stdout)])
    assert dl.split("\n")[::7] == [
        "r0102701022001007001_0001_wfi19_dark_uncal.asdf",
        "r0102701022001008001_0003_wfi19_dark_uncal.asdf",
        "r0102701023001007001_0005_wfi19_dark_uncal.asdf",
        "r0102701023001001001_0002_wfi19_dark_uncal.asdf",
        "r0102701023001001001_0009_wfi19_dark_uncal.asdf",
        "r0102701023001002001_0006_wfi19_dark_uncal.asdf",
        "r0101101010001001001_0003_wfi19_dark_uncal.asdf",
        "r0101101010001002001_0005_wfi19_dark_uncal.asdf",
        "r0102501011001014001_0010_wfi19_dark_uncal.asdf",
    ]


def test_security():
    """Test for security flags."""

    with pytest.raises(ValueError):
        write_reffile_scripts.make_download_script([");\n# catch bad command here\n@files = ("])


def test_expandfile():
    """Test for _expandfile utility."""

    assert write_reffile_scripts._expandfile("r0102501011001008001_0007") == ["r0102501011001008001_0007"]
