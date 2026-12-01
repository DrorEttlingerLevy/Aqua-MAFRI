#!/usr/bin/env python
"""Validate the feeding-intensity label with XGBoost and Random Forest (paper Tables 1, 2).

    python scripts/validate_models.py                          # normalised label (Table 1)
    python scripts/validate_models.py --target label_raw       # unnormalised label (Table 2 row 2)

Writes outputs/validation/<target>_metrics.csv, <target>_importance.csv,
<target>_pearson.csv and <target>_results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aqua_mafri.config import add_config_args, config_from_args  # noqa: E402
from aqua_mafri.io import LOGGER, setup_logging  # noqa: E402
from aqua_mafri.validation import evaluate, metrics_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--events", help="Events CSV (default: <output_dir>/events.csv)")
    ap.add_argument("--target", choices=["label_norm", "label_raw"], help="Override validation.target")
    ap.add_argument("--out", help="Override paths.output_dir")
    args = ap.parse_args()
    setup_logging()
    cfg = config_from_args(args)
    if args.target:
        cfg["validation"]["target"] = args.target

    out_dir = Path(args.out or cfg["paths"]["output_dir"])
    events = pd.read_csv(args.events or out_dir / "events.csv")
    res = evaluate(events, cfg)
    target = res["target"]

    vdir = out_dir / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    table = metrics_table(res)
    table.to_csv(vdir / f"{target}_metrics.csv", index=False)
    imp = pd.DataFrame(
        [{"model": n, "kind": k, **m[f"{k}_importance"]} for n, m in res["models"].items() for k in ("impurity", "permutation")]
    )
    imp.to_csv(vdir / f"{target}_importance.csv", index=False)
    res["pearson"].to_csv(vdir / f"{target}_pearson.csv")

    serialisable = {k: v for k, v in res.items() if k != "pearson"}
    (vdir / f"{target}_results.json").write_text(json.dumps(serialisable, indent=2, default=str))

    LOGGER.info("%d events, target=%s", res["n_events"], target)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.drop(columns=["best_params"]).to_string(index=False))
        print()
        print(imp.to_string(index=False))


if __name__ == "__main__":
    main()
