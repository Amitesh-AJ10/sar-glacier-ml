#!/usr/bin/env python3
"""
download_data.py
================
Helper script to guide downloading the Sen1Floods11 hand-labeled subset
and validate that the directory structure is correct before training.

Usage
-----
  python src/download_data.py

The script will:
  1. Show exact gsutil commands for downloading S1Hand and LabelHand.
  2. If the data is already present, print a summary of what was found.
  3. Verify file count and naming convention.

Manual download (if no gsutil / gcloud)
----------------------------------------
  1. Go to: https://github.com/cloudtostreet/Sen1Floods11
  2. Click the Google Drive link in the README to access hand-labeled data.
  3. Download only:
       flood_events/HandLabeled/S1Hand/     (SAR images)
       flood_events/HandLabeled/LabelHand/  (binary masks)
  4. Place them at:
       data/sen1floods11/S1Hand/*.tif
       data/sen1floods11/LabelHand/*.tif

Expected file counts
--------------------
  S1Hand/    : ~446 .tif files (VV+VH 2-band, 512×512)
  LabelHand/ : ~446 .tif files (single-band binary mask, 0/1/255)
"""

import os
import glob
import sys

DATA_DIR  = os.path.join("data", "sen1floods11")
S1_DIR    = os.path.join(DATA_DIR, "S1Hand")
LBL_DIR   = os.path.join(DATA_DIR, "LabelHand")

GSUTIL_CMDS = [
    "# Option A — Google Cloud Storage (fastest, ~2 GB total)",
    "gsutil -m cp -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand    data/sen1floods11/",
    "gsutil -m cp -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand data/sen1floods11/",
    "",
    "# Option B — AWS S3 mirror",
    "aws s3 cp --recursive s3://sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand    data/sen1floods11/S1Hand/",
    "aws s3 cp --recursive s3://sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand data/sen1floods11/LabelHand/",
]

def main():
    print("=" * 60)
    print("  Sen1Floods11 Data Setup Checker")
    print("=" * 60)

    s1_files  = sorted(glob.glob(os.path.join(S1_DIR,  "*.tif")))
    lbl_files = sorted(glob.glob(os.path.join(LBL_DIR, "*.tif")))

    if len(s1_files) == 0 or len(lbl_files) == 0:
        print("\n  ✗ Data not found.\n")
        print("  Run ONE of the following to download the data:\n")
        for cmd in GSUTIL_CMDS:
            print(f"    {cmd}" if cmd else "")
        print()
        print("  Then run this script again to verify, and start training with:")
        print("    python src/train.py --data_dir data/sen1floods11")
        sys.exit(1)

    print(f"\n  ✓ S1Hand    : {len(s1_files)} files  →  {S1_DIR}")
    print(f"  ✓ LabelHand : {len(lbl_files)} files  →  {LBL_DIR}")

    if len(s1_files) != len(lbl_files):
        print(f"\n  ⚠ File count mismatch! S1={len(s1_files)} vs Labels={len(lbl_files)}")
        print("    Check that both folders downloaded completely.")
        sys.exit(1)

    # Quick sanity: check that basenames align (ignoring suffix differences)
    import re
    def basename_key(p):
        name = os.path.splitext(os.path.basename(p))[0]
        # Sen1Floods11 naming: <location>_<date>_<orbit>_<suffix>
        # Strip trailing _S1 or _label
        name = re.sub(r'_(S1|label|Label|LabelHand|S1Hand)$', '', name, flags=re.IGNORECASE)
        return name

    s1_keys  = [basename_key(p) for p in s1_files]
    lbl_keys = [basename_key(p) for p in lbl_files]
    mismatches = [(s, l) for s, l in zip(s1_keys, lbl_keys) if s != l]

    if mismatches:
        print(f"\n  ⚠ {len(mismatches)} filename mismatches detected (first 3):")
        for s, l in mismatches[:3]:
            print(f"    S1: {s}  vs  Label: {l}")
    else:
        print("  ✓ Filename alignment looks correct.")

    print(f"\n  Ready to train!  Run:")
    print(f"    python src/train.py --data_dir {DATA_DIR}")
    print()


if __name__ == "__main__":
    main()
