#!/usr/bin/env python3
"""Run once, right after the prediction document is posted.

    python lock_design.py 10.5281/zenodo.XXXXXXXX

Writes PREREGISTRATION.json with the DOI and a fingerprint of the design and
of every file that shapes a prompt. From then on run_batch.py refuses to
play for the record if any of those files has changed. It also fingerprints the
analysis, and analyze.py says so in its report if the analysis was changed.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_batch import locked_hash

root = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    sys.exit(__doc__)
target = root / "PREREGISTRATION.json"
if target.exists():
    sys.exit("PREREGISTRATION.json already exists. It is written once and not replaced.")
design = json.loads((root / "design.json").read_text())
target.write_text(json.dumps({
    "doi": sys.argv[1],
    "locked_utc": datetime.now(timezone.utc).isoformat(),
    "locked_sha256": locked_hash(design),
    "locked_files": design["locked_files"],
    "analysis_sha256": locked_hash(design, "analysis_files"),
    "analysis_files": design["analysis_files"],
}, indent=1) + "\n")
print(target.read_text())
