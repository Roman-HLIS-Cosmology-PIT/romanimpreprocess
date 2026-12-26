"""Test for reference file scripts."""

import copy
import json
import os
import subprocess
import tarfile
from pathlib import Path

import asdf
import numpy as np
import pytest
import requests
from astropy.io import fits
from numpy.random import RandomState
from romanimpreprocess.refutils import make_dark_file, make_gain_file, write_reffile_scripts
from romanimpreprocess.utils import basicinfo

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

SW_CFGS = [
    """# Header written by Python
DETECTOR: WFI01
LIGHT:
    indata/r0102701022001007001_0001_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701022001007001_0002_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701022001007001_0003_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701022001007001_0004_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701022001007001_0005_wfi01_dark_uncal_asdf_to.fits
DARK:
    indata/r0102701023001001001_0001_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0002_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0003_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0004_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0005_wfi01_dark_uncal_asdf_to.fits
OUTPUT: /users/PCON0003/cond0007/ref1/target1/01/sw-SCA01-P000
FORMAT: 1
CHAR: Advanced 1 3 3 bfe
TIMEREF: 1
NBIN: 32 32
FULLNL: True True True
NLPOLY: 4 2 14
IPCSUB: True
TIME: 2 7 8 13
HOTPIX: 1000 2000 0.1 0.1
""",
    """# Header written by Python
DETECTOR: WFI01
LIGHT:
    indata/r0102701022001008001_0001_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701022001008001_0002_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701022001008001_0003_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701022001008001_0004_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701022001008001_0005_wfi01_dark_uncal_asdf_to.fits
DARK:
    indata/r0102701023001001001_0006_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0007_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0008_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0009_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001001001_0010_wfi01_dark_uncal_asdf_to.fits
OUTPUT: /users/PCON0003/cond0007/ref1/target1/01/sw-SCA01-P001
FORMAT: 1
CHAR: Advanced 1 3 3 bfe
TIMEREF: 1
NBIN: 32 32
FULLNL: True True True
NLPOLY: 4 2 14
IPCSUB: True
TIME: 2 7 8 13
HOTPIX: 1000 2000 0.1 0.1
""",
    """# Header written by Python
DETECTOR: WFI01
LIGHT:
    indata/r0102701023001007001_0001_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001007001_0002_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001007001_0003_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001007001_0004_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001007001_0005_wfi01_dark_uncal_asdf_to.fits
DARK:
    indata/r0102701023001002001_0001_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001002001_0002_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001002001_0003_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001002001_0004_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001002001_0005_wfi01_dark_uncal_asdf_to.fits
OUTPUT: /users/PCON0003/cond0007/ref1/target1/01/sw-SCA01-P002
FORMAT: 1
CHAR: Advanced 1 3 3 bfe
TIMEREF: 1
NBIN: 32 32
FULLNL: True True True
NLPOLY: 4 2 14
IPCSUB: True
TIME: 2 7 8 13
HOTPIX: 1000 2000 0.1 0.1
""",
    """# Header written by Python
DETECTOR: WFI01
LIGHT:
    indata/r0102701023001008001_0001_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001008001_0002_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001008001_0003_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001008001_0004_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001008001_0005_wfi01_dark_uncal_asdf_to.fits
DARK:
    indata/r0102701023001002001_0006_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001002001_0007_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001002001_0008_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001002001_0009_wfi01_dark_uncal_asdf_to.fits
    indata/r0102701023001002001_0010_wfi01_dark_uncal_asdf_to.fits
OUTPUT: /users/PCON0003/cond0007/ref1/target1/01/sw-SCA01-P003
FORMAT: 1
CHAR: Advanced 1 3 3 bfe
TIMEREF: 1
NBIN: 32 32
FULLNL: True True True
NLPOLY: 4 2 14
IPCSUB: True
TIME: 2 7 8 13
HOTPIX: 1000 2000 0.1 0.1
""",
]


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


def test_makegainfile(tmp_path):
    """Test of making a gain & IPC file."""

    tmp_path = str(tmp_path)

    # download the files
    response = requests.get(
        "https://github.com/Roman-HLIS-Cosmology-PIT/romanimpreprocess/wiki/test-files/summaries.tar.gz"
    )
    response.raise_for_status()
    with open(tmp_path + "/summaries.tar.gz", "wb") as f:
        f.write(response.content)
    with tarfile.open(tmp_path + "/summaries.tar.gz", "r:gz") as f:
        f.extractall(path=tmp_path, filter="data")

    # make summary table
    with open(tmp_path + "/summary-list.txt", "w") as f:
        for j in range(4):
            f.write(f"{tmp_path}/sw-SCA01-P{j:03d}_summary.txt\n")
            with open(f"{tmp_path}/sw-SCA01-P{j:03d}_config.txt", "w") as fc:
                fc.write(SW_CFGS[j])

    # gain & IPC
    make_gain_file.make_gain_ipc_files(tmp_path + "/summary-list.txt", 1, tmp_path + "/temp_gain_WFI01.asdf")
    with asdf.open(tmp_path + "/temp_gain_WFI01.asdf") as af:
        assert np.allclose(
            af["roman"]["data"][64::1024, 64::1024],
            np.array(
                [
                    [2.0129454, 2.0151463, 1.9924954, 2.020286],
                    [1.9651705, 1.9859226, 1.9766626, 1.9838705],
                    [2.0053492, 1.9648409, 1.902744, 1.9503318],
                    [1.9766243, 1.9858745, 1.9341938, 1.9770604],
                ]
            ),
            atol=3.0e-4,
        )
    with asdf.open(tmp_path + "/temp_ipc4d_WFI01.asdf") as af:
        assert np.all(np.abs(np.sum(af["roman"]["data"], axis=(0, 1)) - 1) < 1.0e-4)
        assert np.allclose(
            af["roman"]["data"][:, :, 64, 3136],
            np.array(
                [
                    [3.27916379e-04, 1.04888454e-02, 3.27916379e-04],
                    [1.25893243e-02, 9.52531995e-01, 1.25893243e-02],
                    [3.27916379e-04, 1.04888454e-02, 3.27916379e-04],
                ]
            ),
            atol=5.0e-5,
        )

    # cleanup
    Path(tmp_path + "/temp_gain_WFI01.asdf").unlink()
    Path(tmp_path + "/temp_ipc4d_WFI01.asdf").unlink()


def test_make_dark_file(tmp_path):
    """Test the plumbing for making dark files."""

    tmp_path = str(tmp_path)

    # make simulated MA table
    with open(tmp_path + "/settings.yaml", "w") as f:
        f.write("---\n")
        f.write("READS: [0, 1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 9]\n")
        f.write("...\n")

    # make the noise realizations
    rs = RandomState(12345)
    for ifile in range(4):
        data = np.zeros((10, 4096, 4224), dtype=np.uint16)
        for i in range(10):
            image = np.zeros((4096, 4224))
            image[:, -128:] = rs.normal(loc=24000.0, scale=2.0, size=(4096, 128))
            image[:, :-128] = 500
            image[4:4092, 4:4092] = 500 + 10 * i
            image[128:256, 512:640] = 500 + 20 * i
            image[:, :-128] += rs.normal(loc=0.0, scale=5.0, size=(4096, 4096))
            image[4:4092, 4:4092] += rs.normal(loc=0.0, scale=12.0, size=(4088, 4088))
            data[i] = np.clip(image, 0, 65535).astype(np.uint16)
        fits.PrimaryHDU(data).writeto(tmp_path + f"/sim_noise_{ifile+1:03d}.fits")
        del data

    # dark cube -- just filling in some test values, not physical
    darkcurrent = np.zeros((6, 4096, 4096), dtype=np.float32)
    darkcurrent[0, 4:-4, 4:-4] = 10.0 / 3.04
    darkcurrent[0, 128:256, 512:640] = 20.0 / 3.04
    darkcurrent[2] = darkcurrent[0]
    darkcurrent[1:4:2, ...] = 0.1
    darkcurrent[4] = 5.0 * np.sqrt(2)
    darkcurrent[4, 4:-4, 4:-4] = 13.0 * np.sqrt(2)
    darkcurrent[5] = 28.0
    x = fits.ImageHDU(darkcurrent)
    x.header["DARK1"] = 0
    x.header["DARK1ERR"] = 1
    x.header["DARK2"] = 2
    x.header["DARK2ERR"] = 3
    x.header["CDS"] = 4
    x.header["RESET"] = 5
    x.header["ACN"] = 0.1  # I think this isn't implemented yet but I'm passing it through
    x.header["C_PINK"] = 0.5
    x.header["U_PINK"] = 0.2
    amp33 = np.zeros((2, 4096, 128), dtype=np.float32)
    amp33[0] = 24000.0
    amp33[1] = 2.0
    x33 = fits.ImageHDU(amp33, name="AMP33")
    x33.header["M_PINK"] = 0.8
    x33.header["RU_PINK"] = 0.5

    # this will fail and go to the fallback of a zero array
    fits.HDUList([fits.PrimaryHDU(), x]).writeto(tmp_path + "/noise_summary.fits")
    make_dark_file.build(
        "LET_IT_SNOW_MA_TABLE",
        tmp_path + "/sim_noise_001.fits",
        tmp_path + "/noise_summary.fits",
        6,
        tmp_path + "/test_dark_WFI06.asdf",
        tmp_path + "/settings.yaml",
    )
    with asdf.open(tmp_path + "/test_read_WFI06.asdf") as af:
        assert not af["roman"]["amp33"]["valid"]
        assert np.all(af["roman"]["amp33"]["med"] == 0)

    # now do it right
    fits.HDUList([fits.PrimaryHDU(), x, x33]).writeto(tmp_path + "/noise_summary.fits", overwrite=True)
    del darkcurrent, amp33

    # the build command
    make_dark_file.build(
        "LET_IT_SNOW_MA_TABLE",
        tmp_path + "/sim_noise_001.fits",
        tmp_path + "/noise_summary.fits",
        6,
        tmp_path + "/test_dark_WFI06.asdf",
        tmp_path + "/settings.yaml",
    )

    # will put some tests here
    with asdf.open(tmp_path + "/test_dark_WFI06.asdf") as af:
        meanread = [0.0, 1.0, 2.5, 4.5, 6.5, 8.0]
        nr = [1, 1, 2, 2, 2, 1]
        image = np.zeros((4096, 4224))
        for i in range(6):
            image[:, -128:] = 24000
            image[:, :-128] = 500
            image[4:4092, 4:4092] = 500 + 10 * meanread[i]
            image[128:256, 512:640] = 500 + 20 * meanread[i]
            err = af["roman"]["data"][i] - image[:, :4096]
            err = np.mean(err.reshape((1024, 4, 1024, 4)), axis=(1, 3))
            assert 1.5 < np.mean(err**2 * nr[i]) ** 0.5 < 1.9
        del image

    # dark slope test
    target = np.zeros((4096, 4096), dtype=np.float32)
    target[4:-4, 4:-4] = 10.0 / 3.04
    target[128:256, 512:640] = 20.0 / 3.04
    with asdf.open(tmp_path + "/test_dark_WFI06.asdf") as af:
        assert np.allclose(af["roman"]["dark_slope"], target, rtol=1.0e-4)
    del target

    # read noise test
    with asdf.open(tmp_path + "/test_read_WFI06.asdf") as af:
        assert 12.5 < np.median(af["roman"]["data"]) < 13.5
        assert 27.0 < np.median(af["roman"]["resetnoise"]) < 29.0
        assert 0.09 < af["roman"]["anc"]["ACN"] < 0.11
        assert 0.49 < af["roman"]["anc"]["C_PINK"] < 0.51
        assert 0.19 < af["roman"]["anc"]["U_PINK"] < 0.21
        assert af["roman"]["anc"]["UNIT"] == "DN"

    # cleanup
    for ifile in range(4):
        Path(tmp_path + f"/sim_noise_{ifile+1:03d}.fits").unlink()
    Path(tmp_path + "/noise_summary.fits").unlink()
    Path(tmp_path + "/test_dark_WFI06.asdf").unlink()
    Path(tmp_path + "/test_dark_WFI06_asdf_data.fits").unlink()
    Path(tmp_path + "/test_read_WFI06.asdf").unlink()
    Path(tmp_path + "/test_read_WFI06_asdf_data.fits").unlink()


def test_basicinfo(tmp_path):
    """Test for basic info. Makes a stub file that just has metadata."""

    fn = str(tmp_path) + "/simple.asdf"
    d = np.zeros((5, 32, 32), dtype=np.uint16)
    d[0] = 16
    d[1] = 20
    d[2] = 24
    d[3] = 28
    d[4] = 32
    asdf.AsdfFile(
        {"roman": {"data": d, "meta": {"rcs": True, "exposure": {"read_pattern": [[1], [2], [3], [4], [5]]}}}}
    ).write_to(fn)
    s = basicinfo.getdata(fn).split("\n")
    assert s[0].split("/")[-1] == "simple.asdf"
    assert s[1] == "reads [1 2 3 4 5]"
    ms = s[2].split(" ")
    assert ms[0] == "median"
    assert ms[1] == "slope"
    assert 3.99 < float(ms[2]) < 4.01
    assert ms[3] == "DN/frame"
    assert s[3] == "rcs = True"


def test_security():
    """Test for security flags."""

    with pytest.raises(ValueError):
        write_reffile_scripts.make_download_script([");\n# catch bad command here\n@files = ("])


def test_expandfile():
    """Test for _expandfile utility."""

    assert write_reffile_scripts._expandfile("r0102501011001008001_0007") == ["r0102501011001008001_0007"]
