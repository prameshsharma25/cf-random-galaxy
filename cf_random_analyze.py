#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cf_random_analyze.py — Galaxy wrapper for the CF-random analysis phase.

Runs blind_screening (Foldseek structural self-search → PCA → HDBSCAN
clustering → PyMol session) on a directory of predicted PDB files produced
by cf_random_predict.py / the CF-random Predict Galaxy tool.

The Galaxy tool command copies all PDBs into
    blind_prediction/<pname>/
before calling this script so that blind_screening sees the expected
directory layout regardless of which prediction mode was used upstream.

Arguments accepted
------------------
--pname       Protein / job name  (must match the predict step)
--option      blind | AC | FS     (passed through to blind_screening)
--input_dir   Directory containing the PDB files (default: blind_prediction/<pname>)

Outputs expected by Galaxy (written by blind_screening internally)
------------------------------------------------------------------
  blind_prediction/<pname>/<pname>-cluster.png
  blind_prediction/<pname>/<pname>-structures_of_interest.csv
  blind_prediction/<pname>/<pname>-structures_of_interest.pse
  structures_all.csv                   (written to cwd by blind_screening)
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser(description="CF-random analysis wrapper")
    p.add_argument(
        "--pname",
        type=str,
        required=True,
        help="Protein / job name (must match predict step)",
    )
    p.add_argument(
        "--option",
        type=str,
        default="blind",
        choices=["blind", "AC", "FS"],
        help="Prediction mode used upstream",
    )
    p.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Directory containing PDB files " "(default: blind_prediction/<pname>)",
    )
    return p.parse_args()


def check_foldseek_done(input_dir, file_threshold=640):
    total_files = sum(len(files) for _, _, files in os.walk(input_dir))
    return total_files >= file_threshold


def count_subdirs(directory):
    """Count immediate and nested sub-directories under `directory`."""
    count = 0
    for _, cur_dirs, _ in os.walk(directory):
        count += len(cur_dirs)
    return count


def main():
    args = parse_args()

    try:
        from search_w_foldseek_cluster import blind_screening
    except ImportError as exc:
        sys.exit(
            f"ERROR: Could not import blind_screening from "
            f"search_w_foldseek_cluster: {exc}\n"
            f"Make sure cf_random_src/code is on PYTHONPATH."
        )

    pname = args.pname
    blind = "blind_prediction"
    input_dir = args.input_dir or os.path.join(blind, pname)

    input_dir = input_dir.rstrip("/")

    if not os.path.isdir(input_dir):
        sys.exit(
            f"ERROR: input directory does not exist: {input_dir}\n"
            f"Make sure the CF-random Predict tool ran successfully and "
            f"the Galaxy tool command copied PDBs into {input_dir}."
        )

    pdb_files = [f for f in os.listdir(input_dir) if f.endswith(".pdb")]
    if not pdb_files:
        sys.exit(f"ERROR: No PDB files found in {input_dir}. " f"Nothing to analyze.")

    print(f"Found {len(pdb_files)} PDB file(s) in {input_dir}")

    fseek_done = check_foldseek_done(input_dir)
    if fseek_done:
        print("Foldseek search appears already complete — running clustering.")
    else:
        print("Running Foldseek search + clustering via blind_screening.")

    blind_pred_path = input_dir
    print(f"blind_pred_path passed to blind_screening: {blind_pred_path}")

    blind_screening(pname, blind_pred_path)

    expected = {
        "cluster plot": os.path.join(input_dir, f"{pname}-cluster.png"),
        "structures of interest": os.path.join(
            input_dir, f"{pname}-structures_of_interest.csv"
        ),
        "PyMol session": os.path.join(input_dir, f"{pname}-structures_of_interest.pse"),
        "all structures": "structures_all.csv",
    }

    missing = [label for label, path in expected.items() if not os.path.isfile(path)]

    if missing:
        # Warn rather than hard-fail — blind_screening may write files with
        # slightly different names depending on the CF-random version.
        print(
            "WARNING: the following expected outputs were not found:\n  "
            + "\n  ".join(missing)
        )
    else:
        print("All expected outputs confirmed present.")

    print("CF-random analysis complete.")


if __name__ == "__main__":
    main()
