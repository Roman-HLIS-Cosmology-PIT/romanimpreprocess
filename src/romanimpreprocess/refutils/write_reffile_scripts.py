"""Functions to write the reference file scripts."""

import os
import sys
import time
from pathlib import Path

import yaml


def _expandfile(fn):
    """Expands a file name range into a list of files.

    Parameters
    ----------
    fn : str or list of str
        A file name range separated with a hyphen, e.g., ``r0102501011001008001_0007-0009``.
        No hyphens are allowed except for the range. The range is inclusive.

        If a list is provided, combines the lists from all the files.

    Returns
    -------
    list of str
        A list of the associated file names, in the above case this will have 3 files ending in
        ``0007`` through ``0009``.
    """

    # convert to list if needed
    if isinstance(fn, str | Path):
        return [str(fn)]

    out = []
    for f in fn:
        imax = f.split("-")[-1]
        start = "-".join(f.split("-")[:-1])
        ndigit = len(imax)
        imin = int(start[-ndigit:])
        imax = int(imax)
        stem = start[:-ndigit]
        fstr = "{:0" + str(ndigit) + "d}"
        out += [stem + fstr.format(i) for i in range(imin, imax + 1)]
    return out


def make_download_script(files):
    """Writes a download script.

    Parameters
    ----------
    files : list of str
        The files to download.

    Returns
    -------
    str
        The download instructions as a perl script.
    """

    out = "# setup for solid-waffle run\n"
    out += "($sca) = @ARGV;\n\n"
    out += "# now download the data\n"
    out += "@files = (\n"
    for i, f in enumerate(files):
        # check on the file list
        if not f.replace("_", "x").isalnum():
            raise ValueError(f"non-alphanumeric string {f} not allowed")

        out += '  (sprintf "' + f + '_wfi%02d_dark_uncal.asdf", $sca)'
        if i != len(files) - 1:
            out += ","
        out += "\n"
    out += ");\n\n"

    out += "\n# for testing, if the SCA is out of range, print the list and exit here\n"
    out += "if ($sca > 18) { for $f (@files) {\n"
    out += '  print "$f\\n";\n'
    out += "}\nexit 74;\n}\n\n"

    # now the download part
    out += "for $f (@files) {\n"
    out += '  print "fetching $f <-- $ff\\%2F$f\\n";\n'
    out += (
        "  $ex = qq|curl --fail --retry 5 --retry-delay 30 --retry-all-errors -H "
        '"Authorization: token \\$MAST_API_TOKEN"'
        ' -L -X GET "https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product?'
        'product_name=$f\\%2F$f" --output "indata/$f"|;\n'
    )
    out += "  system $ex;\n"
    out += (
        '  unlink "indata/$fa" if $? != 0;'
        "  # delete failed or partial downloads so the count check catches them\n"
    )
    out += '  system "python -m romanimpreprocess.utils.basicinfo indata/$f";\n'
    out += "}\n"

    return out


def make_linearity_json(cfg, nfiles, ndark):
    """Writes the linearity perl script that writes the JSON file.

    Parameters
    ----------
    cfg : dict or str or Path
        A configuration dictionary, or a YAML file path.
    nfiles : list of int
        The number of flat files in each group.
    ndark : int
        Number of dark files to use.

    Returns
    -------
    str
        A perl script to be called within a submitted job.
    """

    perlscript = "# read which SCA and temporary directory we're using\n($SCA, $INDIR) = @ARGV;\n\n"

    # now start writing the JSON file
    perlscript += "print qq~\\{\\n~;\n"
    perlscript += "\n# This can be un-commented to write only a portion of the image for de-bugging\n"
    perlscript += '#print qq~"STOP": 2,\\n~;\n'
    perlscript += "\n# the SCA number\n$SCAint = int($SCA);\n"
    perlscript += 'print qq~"SCA": $SCAint,\\n~;\n\n'

    perlscript += (
        "\n# Yhis section gives the information on the ramps that you want to use in the linearity fit.\n"
    )
    perlscript += "# You can include multiple groups --- usually, a regular flat (Flat) then others"
    perlscript += " with lower or higher illumination.\n"
    perlscript += "# (Each group must be a single illumination level.)\n"
    perlscript += "# In each case, take NRAMP ramp files with the numbering beginning at START.\n"
    perlscript += "# TSTART is the first time to use in the ramp (starting at 1).\n"
    perlscript += 'print qq~"RAMPS": [\\n~;\n'

    # which slice to start with?
    # 1 = read-reset, 2 = 1st read after reset, 3 = next available read
    tstart = cfg.get("TSTART", 3)

    # flats
    for k in range(len(nfiles)):
        perlscript += f"# flat group {k} of {len(nfiles)}:\n"
        perlscript += "print qq~\\{\\n~;\n"
        perlscript += 'print qq~  "FORMAT": 1,\\n~;\n'
        perlscript += (
            'print qq~  "FILE": "$INDIR/99999999_SCA$SCA\\_Flat' + f"{k+1:03d}" + '_001.fits",\\n~;\n'
        )
        perlscript += 'print qq~  "START": 1,\\n~;\n'
        perlscript += 'print qq~  "NRAMP": ' + str(nfiles[k]) + ",\\n~;\n"
        perlscript += 'print qq~  "TSTART": ' + str(tstart) + "\\n~;\n"
        perlscript += "print qq~\\},\\n~;\n"

    # darks
    perlscript += "\n# including darks as well -- a dark ramp won't pull the fit,\n"
    perlscript += "# but since it's just for subtraction and the read noise is tiny\n"
    perlscript += "# compared to the Poisson noise in the flat, it's OK to have a smaller number here.\n"
    perlscript += "print qq~\\{\\n~;\n"
    perlscript += 'print qq~  "FORMAT": 1,\\n~;\n'
    perlscript += 'print qq~  "FILE": "$INDIR/99999999_SCA$SCA\\_Noise_001.fits",\\n~;\n'
    perlscript += 'print qq~  "START": 1,\\n~;\n'
    perlscript += 'print qq~  "NRAMP": ' + str(ndark) + ",\\n~;\n"
    perlscript += 'print qq~  "TSTART": ' + str(tstart) + "\\n~;\n"
    perlscript += "print qq~\\}\\n~;\n"
    perlscript += "\nprint qq~],\\n~;\n"
    perlscript += (
        "\n# in the above, the last set of ramps is the dark (needed to subtract to get the P-flat)\n"
    )
    perlscript += 'print qq~"DARK": -1,\\n~;\n'

    # frame time
    perlscript += "# set to flight frame time instead of acceptance testing (3.04 s)\n"
    perlscript += 'print qq~"TFRAME": 3.16247,\\n~;\n'

    # order of the polynomial to fit
    perlscript += "\n# order of the polynomial to fit\n"
    perlscript += 'print qq~"P_ORDER": ' + str(cfg.get("P_ORDER", 6)) + ",\\n~;\n"

    # where the output file goes
    # note both a .asdf and a .fits will be generated
    perlscript += (
        'print qq~"OUTPUT": "'
        + cfg["DIRS"]["TARGET"]
        + "/$SCA/roman_wfi_linearitylegendre_"
        + cfg["TAG"]
        + '\\_SCA$SCA.asdf",\\n~;\n'
    )

    # we want SIGN=1 for an increasing ramp
    perlscript += '\n# we want SIGN=1 for an increasing ramp\nprint qq~"SIGN": 1,\\n~;\n'
    perlscript += 'print qq~"SLOPECUT": ' + str(cfg.get("SLOPECUT", 0.25)) + ",\\n~;\n"

    # additional parameters for the weighting, if requested
    for ap in ["WEIGHT_ALPHA", "WEIGHT_BETA", "WEIGHT_GAMMA"]:
        if ap in cfg:
            perlscript += 'print qq~"' + ap + '": ' + str(cfg[ap]) + ",\\n~;\n"

    # where to get the bias value (so linearized signal is set to 0 and its derivative is set to 1 here)
    # "PATH" is where to find the bias in the asdf tree
    # note this is from .asdf so SLICE=1 takes the *2nd* frame as a bias
    perlscript += 'print qq~"BIAS":\\n~;\n'
    perlscript += "print qq~  \\{\\n~;\n"
    perlscript += (
        'print qq~    "FILE": "'
        + cfg["DIRS"]["TARGET"]
        + "/$SCA/roman_wfi_dark_"
        + cfg["TAG"]
        + '_SCA$SCA.asdf",\\n~;\n'
    )
    perlscript += 'print qq~    "PATH": ["roman", "data"],\\n~;\n'
    perlscript += 'print qq~    "SLICE": 1\\n~;\n'
    perlscript += "print qq~  \\},\\n~;\n"

    # how many DN below the bias to set the polynomial range
    perlscript += '\nprint qq~"NEGATIVEPAD": ' + str(cfg.get("NEGATIVEPAD", 500)) + "\\n~;\n"

    perlscript += "\nprint qq~\\}\\n~;"

    return perlscript


def writescripts(cfg, outdir=None):
    """Writes a set of reference file scripts to a directory.

    Parameters
    ----------
    cfg : dict or str or Path
        A configuration dictionary, or a YAML file path.

        The configuration should have:

        -

    outdir : str, optional
        The directory in which to write all the configurations.
        If not given, defaults to the ``["DIRS"]["JOB"]`` in the configuration.

    Returns
    -------
    None
    """

    # convert to dictionary as needed
    if isinstance(cfg, str | Path):
        with open(cfg, "r") as file:
            cfg = yaml.safe_load(file)

    # resolve paths
    if outdir is not None:
        cfg["DIRS"]["JOB"] = outdir
    for x in ["JOB", "TARGET", "STAGING"]:
        cfg["DIRS"][x] = str(Path(cfg["DIRS"][x]).resolve())

    account = cfg.get("ACCOUNT", None)
    timelimit = cfg.get("TIMELIMIT", "24:00:00")
    ncpu = int(cfg.get("CPUS_PER_TASK", 1))
    tag = cfg.get("TAG", "UNKNOWNTAG")

    # make job directory
    os.makedirs(cfg["DIRS"]["JOB"], exist_ok=True)

    # build job script
    jobscript = "#!/bin/bash\n"
    if account is not None:
        jobscript += f"#SBATCH --account={account}\n"
    jobscript += f"#SBATCH --ntasks=1\n#SBATCH --cpus-per-task={ncpu}\n#SBATCH --time={timelimit}\n"
    jobscript += "#SBATCH --output=output_%A_%a.log\n#SBATCH --error=error_%A_%a.log\n"
    jobscript += "#SBATCH --array=1-18" + (f"%{cfg['N_PARALLEL']}" if "N_PARALLEL" in cfg else "") + "\n"
    jobscript += f"#SBATCH --job-name=romanref{int(1000 * float(time.time()))}\n"

    jobscript += "\n# Set up environment\n"
    jobscript += f"export READPATTERNNAME=\"{cfg['READ_PATTERN']['NAME']}\"\n"
    jobscript += f'export TAG="{tag}"\n'
    jobscript += 'export USESCA=$(printf "%02d" $SLURM_ARRAY_TASK_ID)\n'
    jobscript += f"export TARGETDIR={cfg['DIRS']['TARGET']}/$USESCA\n"

    # temporary and target directory
    jobscript += "\n# set up directories\n"
    jobscript += f"JOBTMPDIR={cfg['DIRS']['STAGING']}/loc-$SLURM_JOB_ID-$USESCA\n"
    jobscript += "echo $JOBTMPDIR\n\n"
    jobscript += "mkdir -p $JOBTMPDIR\ncd $JOBTMPDIR || exit 1\n# trap 'cd /; rm -r $JOBTMPDIR' EXIT\n"
    jobscript += "# trap 'exit 1' TERM INT\nmkdir indata\n"

    # download script
    lf = cfg["DIRS"]["JOB"] + "/dl-$SLURM_JOB_ID.lock"
    jobscript += '\nLOCKFILE="' + lf + '"\n'
    jobscript += "\n# download files from MAST\n"
    files_to_download = []
    for leaf in ["CORRELATION_FLATS", "CORRELATION_DARKS", "LINEARITY_FLATS"]:
        for x in cfg["DATA"][leaf]:
            files_to_download += _expandfile(x)
    with open(cfg["DIRS"]["JOB"] + "/dl.pl", "w") as f:
        f.write(make_download_script(files_to_download))
    jobscript += "(\nflock -x 200\n"
    jobscript += "  perl $SLURM_SUBMIT_DIR/dl.pl $USESCA\n"
    jobscript += "  mkdir -p $TARGETDIR  # putting target build inside the lock to avoid conflicts\n"
    jobscript += ') 200>"$LOCKFILE"\n\n'
    jobscript += "# stop if any download came back as a tiny error page instead of data\n"
    jobscript += "nexp=" + str(len(files_to_download)) + "\n"
    jobscript += 'ngot=$(find indata -name "*.asdf" -size +1000k | wc -l)\n'
    jobscript += (
        'if [ "$ngot" -ne "$nexp" ]; then echo "ERROR: only $ngot of $nexp downloads succeeded"; exit 1; fi\n'
    )

    # convert to fits
    jobscript += "\n# convert to fits\n"
    jobscript += "cd indata\npwd\n"
    jobscript += (
        'python -c "from solid_waffle.asdf_to_fits import main as m;'
        " m(output_dir='.', format='flight_eng')\" || exit 1\n"
    )
    jobscript += "rm -f *_uncal.asdf\ncd ..\n"
    jobscript += 'echo "Files in indata/ :"\nls -lt indata/\necho ""\n'

    # build and run solid-waffle configs
    jobscript += "\n# solid-waffle runs\n"
    jobscript += 'echo "" > summary_files_$USESCA.txt; rm summary_files_$USESCA.txt # suppress warning\n'
    jobscript += "# write test script\n"
    jobscript += 'echo "import sys" > test_run.py\n'
    jobscript += 'echo "from solid_waffle.correlation_run import run_ir_all" >> test_run.py\n'
    jobscript += 'echo "run_ir_all(sys.argv[1])" >> test_run.py\n'
    nrun = len(cfg["DATA"]["CORRELATION_FLATS"])
    for k in range(nrun):
        for j in range(1, 19):
            with open(cfg["DIRS"]["JOB"] + f"/config{k:03d}_{j:02d}.txt", "w") as f:
                f.write("# Header written by Python\n")
                f.write(f"DETECTOR: WFI{j:02d}\n")
                f.write("LIGHT:\n")
                for fn in _expandfile(cfg["DATA"]["CORRELATION_FLATS"][k]):
                    f.write(f"    indata/{fn}_wfi{j:02d}_dark_uncal_asdf_to.fits\n")
                f.write("DARK:\n")
                for fn in _expandfile(cfg["DATA"]["CORRELATION_DARKS"][k]):
                    f.write(f"    indata/{fn}_wfi{j:02d}_dark_uncal_asdf_to.fits\n")
                f.write(f"OUTPUT: {cfg['DIRS']['TARGET']}/{j:02d}/sw-SCA{j:02d}-P{k:03d}\n")
                if j == 1:
                    jobscript += (
                        f"echo {cfg['DIRS']['TARGET']}/$USESCA/sw-SCA$USESCA-P{k:03d}_summary.txt"
                        f" >> summary_files_$USESCA.txt\n"
                    )
                f.write("\n# below is passed from the reference file config\n")
                f.write(cfg["SOLID_WAFFLE"])

        # write the parallel solid-waffle commands
        jobscript += (
            "python test_run.py $SLURM_SUBMIT_DIR/config" + f"{k:03d}"
            "_$USESCA.txt > $TARGETDIR/sw-SCA$USESCA-P" + f"{k:03d}" + ".log &\n"
        )
    jobscript += "wait\n"  # wait for solid-waffle to finish
    jobscript += "rm test_run.py\n"  # we don't need this anymore

    # now make the gain and IPC files
    jobscript += "\n# now make the gain and IPC files\npwd\n"
    jobscript += (
        "python -m romanimpreprocess.refutils.make_gain_file summary_files_$USESCA.txt $USESCA"
        " $TARGETDIR/roman_wfi_gain_${TAG}_SCA$USESCA.asdf\n"
    )
    jobscript += "rm summary_files_$USESCA.txt  # this is no longer needed\n"

    # now name the dark files
    jobscript += "\n# aliases for the dark files\n"
    i = 0
    for dfl in cfg["DATA"]["CORRELATION_DARKS"]:
        for df in _expandfile(dfl):
            jobscript += "ln -s " + df + "_wfi${USESCA}_dark_uncal_asdf_to.fits "
            jobscript += "$JOBTMPDIR/indata/99999999_SCA${USESCA}_Noise_" + f"{i+1:03d}" + ".fits\n"
            i += 1
    ndark = i
    jobscript += f"NDARK={i:d}\n"
    jobscript += "ls -l $TMPDIR/indata/99999999_*\n"

    # run the noise script
    jobscript += "\n# run the noise script\n"
    jobscript += (
        "python -m solid_waffle.noise_run -f 1 -i $JOBTMPDIR/indata/99999999_SCA${USESCA}_Noise_001.fits"
        " -o $TARGETDIR/noise_SCA$USESCA.fits -n $NDARK -t 3 -cd 5.0 -rh 7 -tn 34 -ro\n"
    )
    # here:
    # 3 = frame to start dark current determination (reset = 1, reset + 2 = 3)
    # 5.0 = cutoff for 'low CDS' pixel
    # 7 = row overhead (placeholder, not actually propagated into the reference files)
    # 34 = number of frames to use for 'total' noise and dark current determination
    # -ro = include reference output in build

    # build the dark file for this read pattern
    jobscript += "\n# build the dark file for this read pattern\n"
    jobscript += 'echo "---" > settings_$READPATTERNNAME.yaml\n'
    jobscript += 'echo "READS: ' + str(cfg["READ_PATTERN"]["READS"]) + '" >> settings_$READPATTERNNAME.yaml\n'
    jobscript += 'echo "..." >> settings_$READPATTERNNAME.yaml\n'
    jobscript += (
        "python -m romanimpreprocess.refutils.make_dark_file $READPATTERNNAME"
        " $JOBTMPDIR/indata/99999999_SCA${USESCA}_Noise_001.fits"
        " $TARGETDIR/noise_SCA$USESCA.fits $USESCA $TARGETDIR/roman_wfi_dark_${TAG}_SCA$USESCA.asdf"
        " settings_$READPATTERNNAME.yaml\n"
    )

    # link linearity files
    jobscript += "\n# link linearity files\n"
    nblk = 0
    nfiles = []
    for leaf in ["CORRELATION_FLATS", "LINEARITY_FLATS"]:
        for x in cfg["DATA"][leaf]:
            theseflats = _expandfile(x)
            n = len(theseflats)
            nfiles.append(n)
            for i in range(n):
                jobscript += (
                    "ln -s $JOBTMPDIR/indata/" + theseflats[i] + "_wfi${USESCA}_dark_uncal_asdf_to.fits "
                )
                jobscript += (
                    " $JOBTMPDIR/indata/99999999_SCA${USESCA}_Flat" + f"{nblk+1:03d}_{i+1:03d}" + ".fits\n"
                )
            nblk += 1
    jobscript += (
        "# numbers of files: " + str(nfiles) + "\n"
    )  # this is just leaving a comment when we write the script

    # make the linearity json file
    with open(cfg["DIRS"]["JOB"] + "/linearity.pl", "w") as f:
        f.write(make_linearity_json(cfg, nfiles, ndark))

    jobscript += "\n# build linearity file\n"
    jobscript += (
        "perl $SLURM_SUBMIT_DIR/linearity.pl $USESCA $JOBTMPDIR/indata > linearity_pars_$USESCA.json\n"
    )
    jobscript += "cat linearity_pars_$USESCA.json\n"
    jobscript += "cp linearity_pars_$USESCA.json $TARGETDIR/\n"
    jobscript += "python -m solid_waffle.linearity_run linearity_pars_$USESCA.json\n"

    # 6. post-process to get pflat, saturation and bias correction
    jobscript += "python -m romanimpreprocess.refutils.postprocess_calfiles "
    jobscript += (
        "$TARGETDIR/roman_wfi_linearitylegendre_" + cfg["TAG"] + "_SCA$USESCA.asdf $USESCA $READPATTERNNAME\n"
    )

    # 7. build the mask
    jobscript += (
        "python -m romanimpreprocess.refutils.makemask $TARGETDIR/roman_wfi_mask_"
        + str(cfg["TAG"])
        + "_SCA$USESCA.asdf $USESCA\n"
    )

    # tear down: the trap above deletes $TMPDIR when the script exits
    jobscript += "\ncd ..\n"

    # save job script
    with open(cfg["DIRS"]["JOB"] + "/reference_file_build.job", "w") as f:
        f.write(jobscript)


if __name__ == "__main__":  # pragma: no cover
    writescripts(sys.argv[1], sys.argv[2])
