"""Post hoc n = 8 analysis of the user study (G2): the same analysis as analyze_study.py, written to a separate folder.

The locked primary analysis (n = 4, P01-P04) is in results/<study name>/ and is not touched. This script runs the
identical code (segreview.study_analysis.analyze) on all sessions now in data/study/<study name>/sessions/ and
writes to results/<study name>/extension_n8/. Decided 2026-11-29 before any new session (analysis plan, "Changes
after locking"); first run 2026-11-29 by an equivalent inline call, this script reproduces that output exactly.

Usage: uv run python scripts/analyze_study_extension.py --config configs/study.yaml
"""

import argparse
from pathlib import Path

from segreview.config import REPO_ROOT
from segreview.study import load_study_config, study_dir
from segreview.study_analysis import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="study config, e.g. configs/study.yaml")
    parser.add_argument("--out-name", default="extension_n8", help="subfolder of results/<study name>/")
    args = parser.parse_args()
    study, source = load_study_config(args.config)
    out_dir = REPO_ROOT / "results" / study["name"] / args.out_name
    result = analyze(study, source, study_dir(study) / "sessions", out_dir)
    if result is None:
        print("No participant sessions. Nothing written.")
        return
    tests = result["tests"]
    print(tests[["outcome", "hypothesis", "n", "mean_diff", "ci_low", "ci_high", "p", "conclusion"]].round(4)
          .to_string(index=False))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
