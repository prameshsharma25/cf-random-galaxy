#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cf_random_predict.py — Galaxy wrapper for the CF-random prediction phase.

Mirrors the prediction logic in main.py (AC / FS / blind modes) and writes
all output PDBs under --output_dir so the Galaxy collect-datasets step can
pick them up.  A small manifest file (prediction_output_dir.txt) is written
to the working directory so the tool's second output has something to check.

Arguments accepted
------------------
--fname       MSA folder (monomer .a3m)
--fmname      MSA folder (multimer .a3m)  [optional]
--pdb1        Reference PDB 1  (AC / FS only)
--pdb2        Reference PDB 2  (AC / FS only)
--pname       Job name         (blind mode)
--nMSA        Number of shallow MSA samples  [int, default 4]
--nENS        Number of ensemble samples     [int, default 0]
--option      blind | AC | FS
--type        auto | alphafold2_ptm | alphafold2_multimer_v1/v2/v3
--nESN        Fold-switching region residue ranges (AC / FS only, optional)
--output_dir  Destination directory for PDB outputs
"""

import argparse
import glob
import os
import shutil
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser(description="CF-random prediction wrapper")
    p.add_argument(
        "--fname",
        type=str,
        required=True,
        help="MSA folder produced by ColabFold search",
    )
    p.add_argument(
        "--fmname", type=str, default=None, help="Multimer MSA folder (optional)"
    )
    p.add_argument(
        "--pdb1", type=str, default=None, help="Reference PDB 1 (AC/FS modes)"
    )
    p.add_argument(
        "--pdb2", type=str, default=None, help="Reference PDB 2 (AC/FS modes)"
    )
    p.add_argument("--pname", type=str, default=None, help="Job name for blind mode")
    p.add_argument(
        "--nMSA", type=int, default=4, help="Number of additional shallow MSA samples"
    )
    p.add_argument("--nENS", type=int, default=0, help="Number of ensemble samples")
    p.add_argument(
        "--option",
        type=str,
        required=True,
        choices=["blind", "AC", "FS"],
        help="Prediction mode",
    )
    p.add_argument("--type", type=str, default="auto", help="ColabFold model type")
    p.add_argument(
        "--nESN",
        type=str,
        default=None,
        help="Fold-switching region residue ranges (optional)",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Directory to write output PDB files",
    )
    return p.parse_args()


def resolve_model_type(type_arg, option, pdb1=None):
    """Map --type / --option to a concrete ColabFold model-type string."""
    if type_arg in (None, "auto", "ptm"):
        return "alphafold2_ptm"
    if type_arg == "monomer":
        return "alphafold2"
    if type_arg.startswith("alphafold2_multimer"):
        return type_arg
    if type_arg == "multimer":
        return "alphafold2_multimer_v3"
    return type_arg


def collect_pdbs_to_output(src_dirs, output_dir):
    """Copy every *.pdb found under src_dirs into output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    copied = 0
    for src_dir in src_dirs:
        for pdb_path in glob.glob(os.path.join(src_dir, "**", "*.pdb"), recursive=True):
            dest = os.path.join(output_dir, pdb_path.replace("/", "_").lstrip("_"))
            shutil.copy2(pdb_path, dest)
            copied += 1
    return copied


def write_manifest(path, content):
    with open(path, "w") as fh:
        fh.write(content + "\n")


def determine_pdb1_name(args):
    if args.option == "blind":
        if args.pname is not None:
            return args.pname
        # fallback: strip trailing slashes from fname
        return args.fname.rstrip("/").split("/")[-1]
    elif args.pdb1 is None:
        return args.fname.rstrip("/").split("/")[-1]
    else:
        return os.path.splitext(os.path.basename(args.pdb1))[0]


def clean_prediction_folder(base_dir, name, threshold=8):
    """Remove a stale prediction sub-folder if it exists but is incomplete."""
    target = os.path.join(base_dir, name)
    if os.path.exists(target):
        dir_count = sum(len(cur_dir) for _, cur_dir, _ in os.walk(target))
        if dir_count >= threshold:
            return True  # already done — skip re-prediction
        print(f"Cleaning incomplete folder: {target}")
        shutil.rmtree(target, ignore_errors=True)
    return False


def run_blind(args, pdb1_name, search_dir, model_type):
    from pred_cal_tmscore_blind import prediction_all_blind

    blind = "blind_prediction"
    os.makedirs(blind, exist_ok=True)

    already_done = clean_prediction_folder(blind, pdb1_name)

    if already_done:
        print("Predictions were already done — skipping prediction step.")
    else:
        prediction_all_blind(pdb1_name, search_dir, args.nMSA, model_type)
        print("Finished prediction using full- and shallow random-MSAs.")

    blind_pred_path = os.path.join(blind, pdb1_name)
    return [blind_pred_path], blind_pred_path


def run_ac(args, pdb1_name, pdb2_name, search_dir, search_multi_dir, model_type):
    from pred_cal_tmscore_AC import prediction_all_AC
    from cal_plddt_ACFS import plddt_cal
    from PLOT_AC import plot_2D_scatter_AC

    success = "successed_prediction"
    multi = "multimer_prediction"
    os.makedirs(success, exist_ok=True)

    already_done = clean_prediction_folder(success, pdb1_name)

    if not already_done:
        pred = prediction_all_AC(
            args.pdb1,
            pdb1_name,
            args.pdb2,
            pdb2_name,
            search_dir,
            args.nMSA,
            model_type,
            search_multi_dir,
        )
        shallow_sizes = np.array(pred.size_selection)
        np.savetxt(f"selected_MSA-size_{pdb1_name}.csv", shallow_sizes)
        print("Shallow MSA sizes:", shallow_sizes)

    # pLDDT calculation
    base = multi if model_type == "alphafold2_multimer_v3" else success
    list_org = glob.glob(f"{base}/{pdb1_name}/*full_rand*/")
    list_ran = glob.glob(f"{base}/{pdb1_name}/*max*/")
    plddt_cal(list_org, "full-MSA", pdb1_name, args.nMSA, args.nENS, model_type)
    plddt_cal(list_ran, "random-MSA", pdb1_name, args.nMSA, args.nENS, model_type)

    plot_2D_scatter_AC(
        "full-MSA",
        "random-MSA",
        args.pdb1,
        pdb1_name,
        args.pdb2,
        pdb2_name,
        args.nMSA,
        args.nENS,
        model_type,
    )

    pred_path = os.path.join(base, pdb1_name)
    return [pred_path], pred_path


def run_fs(args, pdb1_name, pdb2_name, search_dir, search_multi_dir, model_type):
    from pred_cal_tmscore_FS import prediction_all
    from cal_plddt_ACFS import plddt_cal
    from PLOT_FS import plot_2D_scatter
    from PLOT_AC import plot_2D_scatter_AC

    success = "successed_prediction"
    multi = "multimer_prediction"
    os.makedirs(success, exist_ok=True)

    already_done = clean_prediction_folder(success, pdb1_name)

    if not already_done:
        pred = prediction_all(
            args.pdb1,
            pdb1_name,
            args.pdb2,
            pdb2_name,
            search_dir,
            args.nMSA,
            model_type,
            search_multi_dir,
        )
        shallow_sizes = np.array(pred.size_selection)
        np.savetxt(f"selected_MSA-size_{pdb1_name}.csv", shallow_sizes)
        print("Shallow MSA sizes:", shallow_sizes)

    # pLDDT calculation
    base = multi if model_type == "alphafold2_multimer_v3" else success
    list_org = glob.glob(f"{base}/{pdb1_name}/*full_rand*/")
    list_ran = glob.glob(f"{base}/{pdb1_name}/*max*/")
    plddt_cal(list_org, "full-MSA", pdb1_name, args.nMSA, args.nENS, model_type)
    plddt_cal(list_ran, "random-MSA", pdb1_name, args.nMSA, args.nENS, model_type)

    if model_type == "alphafold2_multimer_v3":
        plot_2D_scatter_AC(
            "full-MSA",
            "random-MSA",
            args.pdb1,
            pdb1_name,
            args.pdb2,
            pdb2_name,
            args.nMSA,
            args.nENS,
            model_type,
        )
    else:
        plot_2D_scatter(
            "full-MSA",
            "random-MSA",
            args.pdb1,
            pdb1_name,
            args.pdb2,
            pdb2_name,
            args.nMSA,
            args.nENS,
        )

    pred_path = os.path.join(base, pdb1_name)
    return [pred_path], pred_path


def main():
    args = parse_args()

    pwd = os.getcwd() + "/"

    pdb1_name = determine_pdb1_name(args)
    pdb2_name = (
        os.path.splitext(os.path.basename(args.pdb2))[0]
        if args.pdb2 is not None
        else None
    )

    search_dir = pwd + args.fname
    search_multi_dir = (pwd + args.fmname) if args.fmname else None

    model_type = resolve_model_type(args.type, args.option, args.pdb1)

    if "multimer" in model_type:
        os.makedirs("multimer_prediction", exist_ok=True)
    os.makedirs("failed_prediction", exist_ok=True)

    if args.option == "blind":
        src_dirs, pred_path = run_blind(args, pdb1_name, search_dir, model_type)

    elif args.option == "AC":
        if args.pdb1 is None or args.pdb2 is None:
            sys.exit("ERROR: --pdb1 and --pdb2 are required for AC mode.")
        src_dirs, pred_path = run_ac(
            args, pdb1_name, pdb2_name, search_dir, search_multi_dir, model_type
        )

    elif args.option == "FS":
        if args.pdb1 is None or args.pdb2 is None:
            sys.exit("ERROR: --pdb1 and --pdb2 are required for FS mode.")
        src_dirs, pred_path = run_fs(
            args, pdb1_name, pdb2_name, search_dir, search_multi_dir, model_type
        )

    else:
        sys.exit(f"ERROR: Unknown option '{args.option}'")

    n = collect_pdbs_to_output(src_dirs, args.output_dir)
    print(f"Copied {n} PDB file(s) to {args.output_dir}")

    write_manifest("prediction_output_dir.txt", pred_path)
    print(f"Manifest written: {pred_path}")


if __name__ == "__main__":
    main()
