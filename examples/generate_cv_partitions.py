"""
generate_cv_partitions.py – Dataset selection + relevance percentages + CV partitions.
Equivalent of main.R / driver script using R packages UBL + missForestPredict.

WHAT THIS SCRIPT DOES
  1) Locates all KEEL datasets (*.dat) inside `ds_location`
  2) Selects which datasets to process using `ds_n`:
       - int  (e.g., 3)            -> process only dataset #3  (1-based)
       - list (e.g., [1, 4, 7])   -> process only those indices (1-based)
       - "all"                     -> process all datasets
     Indices refer to `ds_names`, sorted list of *.dat files.
  3) For each selected dataset:
       - computes percentage of "relevant/extreme" cases (phi >= phi_thr)
       - generates repeated K-fold CV partitions via cv_partitions()
  4) Writes ONE percentages summary .txt for the selected set.

INPUT FORMAT (KEEL-like)
  - Comment/header lines start with '@'; skipped by read_dataset()
  - Missing values encoded as '?'
  - Last column is the regression target; renamed to 'y' by read_dataset()

OUTPUTS
  A) Percentages summary (single file):
       <script_dir>/<out_prefix>_<tag>.txt
     where <tag> is:
       - dataset base name      (single dataset selected)
       - "all_datasets"         (ds_n == "all")
       - "subset_nK"            (list of length K)

  B) CV partitions for each selected dataset:
       <script_dir>/<out_dir>/<dataset_base>/
     (exact filenames follow naming in cv_partitions())
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Make the library importable when running from the project root ────────────
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from imbreg import (
    phi_control,
    phi,
    cv_partitions,
    read_dataset,
)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PARAMETERS  –  edit here
# ══════════════════════════════════════════════════════════════════════════════

ds_location = "Datasets"   # folder with .dat files (relative to this script)

# Dataset selector
#   int       -> single dataset by 1-based index  (e.g., 3)
#   list[int] -> subset of 1-based indices        (e.g., [1, 4, 7])
#   "all"     -> process every dataset found
ds_n = "all"

seed  = 3       # global random seed (passed to cv_partitions)
times = 6       # CV repetitions
nfold = 5       # folds per CV run
strat = True    # True = stratified folds; False = random folds
SMOGN  = True   # generate SMOGN-resampled training sets
impute = True   # generate imputed (sklearn) train + test sets
infer_cat = True # auto-infer categoricals if unique numeric values <= max_levels
max_levels = 5   # maximum unique numeric values to auto-infer as categories

out_format  = "csv"           # <---- NUEVO: FORMATO DE SALIDA (csv, arff, dat)
NA_symbol   = "<null>"        # missing-value token in written files
out_dir     = "Output"        # CV partition output folder
out_prefix  = "relevant_pct"  # base name for the percentages txt

phi_thr = 0.8   # relevance threshold for counting "rare" cases
thr_rel = 0.8   # same threshold passed to cv_partitions / SMOGN
pert    = 0.01  # GaussNoise perturbation magnitude for SMOGN

# ══════════════════════════════════════════════════════════════════════════════


def _locate_datasets(ds_path: Path) -> list[str]:
    """Return sorted list of *.dat, *.csv, or *.arff filenames inside ds_path."""
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {ds_path}")
    
    names = []
    for ext in ("*.dat", "*.csv", "*.arff"):
        names.extend(p.name for p in ds_path.glob(ext))
        
    names = sorted(names)
    if not names:
        raise FileNotFoundError(f"No .dat, .csv, or .arff files found in: {ds_path}")
    return names


def _select_datasets(ds_names: list[str], ds_n) -> tuple[list[str], str]:
    """
    Return (selected_names, tag) based on the ds_n selector.

    ds_n can be:
      "all"        -> all datasets
      str          -> single dataset by name (e.g., 'ser.dat' or 'ser')
      int          -> single 1-based index (e.g., 3)
      list[int]    -> list of 1-based indices (e.g., [1, 4, 7])
      list[str]    -> list of dataset names (e.g., ['ser.dat', 'aba.dat'])
    """
    if isinstance(ds_n, str):
        if ds_n.lower() == "all":
            return ds_names, "all_datasets"
        # Match by filename or stem
        matched = [nm for nm in ds_names if nm.lower() == ds_n.lower() or Path(nm).stem.lower() == ds_n.lower()]
        if matched:
            return [matched[0]], Path(matched[0]).stem
        raise ValueError(f"Dataset '{ds_n}' not found in available datasets: {ds_names}")

    if isinstance(ds_n, int):
        indices = [ds_n]
    elif isinstance(ds_n, (list, tuple)):
        if all(isinstance(x, str) for x in ds_n):
            matched = []
            for item in ds_n:
                m = [nm for nm in ds_names if nm.lower() == item.lower() or Path(nm).stem.lower() == item.lower()]
                if m:
                    matched.append(m[0])
                else:
                    print(f"Warning: dataset '{item}' not found; skipping.")
            if not matched:
                raise ValueError(f"None of the specified datasets {ds_n} were found.")
            tag = Path(matched[0]).stem if len(matched) == 1 else f"subset_n{len(matched)}"
            return matched, tag
        indices = list(ds_n)
    else:
        raise TypeError(
            f"ds_n must be 'all', a dataset name/list of names, an int, or a list of ints; got {type(ds_n).__name__}."
        )

    n = len(ds_names)
    valid   = [i for i in indices if 1 <= i <= n]
    invalid = [i for i in indices if i < 1 or i > n]
    if invalid:
        print(f"Warning: ignoring ds_n indices outside [1, {n}]: {invalid}")
    if not valid:
        raise ValueError(f"No valid indices in ds_n after filtering (total datasets: {n}).")

    # deduplicate, keep original order of appearance
    seen = set()
    unique_valid = [i for i in valid if not (i in seen or seen.add(i))]
    selected = [ds_names[i - 1] for i in unique_valid]  # 1-based -> 0-based

    if len(selected) == 1:
        tag = Path(selected[0]).stem
    else:
        tag = f"subset_n{len(selected)}"

    return selected, tag


def _compute_pct(ds_name: str, ds_loc: str, thr: float, infer_cat: bool, max_lvls: int) -> float:
    """Load dataset, compute phi, return percentage of rare cases (phi >= thr)."""
    df  = read_dataset(ds_name, ds_loc, infer_categoricals=infer_cat, max_levels=max_lvls)
    y   = df["y"].dropna().values.astype(float)
    pc  = phi_control(y, method="extremes")
    p   = phi(y, pc)
    return float(np.sum(p >= thr) / len(y) * 100)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    rng = np.random.default_rng(seed)

    ds_path = SCRIPT_DIR.parent / ds_location
    ds_names = _locate_datasets(ds_path)

    print(f"\nDatasets found ({len(ds_names)}) – sorted:")
    for idx, nm in enumerate(ds_names, start=1):
        print(f"  [{idx:3d}]  {nm}")

    target_ds, sel_tag = _select_datasets(ds_names, ds_n)

    print(f"\nDatasets selected to process ({len(target_ds)} – tag: '{sel_tag}'):")
    for nm in target_ds:
        print(f"  {nm}")

    # ── Process each selected dataset ────────────────────────────────────────
    pct_rows: list[dict] = []

    for nm in target_ds:
        print(f"\n{'=' * 60}")
        print(f"Processing: {nm}")

        # Compute relevance percentage (R: phi.control + phi + ratio)
        pct = _compute_pct(nm, str(ds_path), phi_thr, infer_cat, max_levels)
        pct_rows.append({"dataset": nm, "relevant_pct": round(pct, 4)})
        print(f"  Relevant cases (phi >= {phi_thr}): {pct:.2f}%")

        # Generate CV partitions
        cv_partitions(
            ds_name=nm,
            ds_location=str(ds_path),
            times=times,
            folds=nfold,
            strat=strat,
            smogn=SMOGN,
            impute=impute,
            infer_categoricals=infer_cat,
            max_levels=max_levels,
            out_dir=str(SCRIPT_DIR.parent / out_dir),
            out_format=out_format,
            na_symbol=NA_symbol,
            thr_rel=thr_rel,
            pert=pert,
            seed=int(rng.integers(0, 2**31)),
        )

        print(f"OK: {nm}")

    print(f"\n{'=' * 60}")

    # ── Write percentages summary ─────────────────────────────────────────────
    pct_df   = pd.DataFrame(pct_rows)
    out_file = SCRIPT_DIR.parent / f"{out_prefix}_{sel_tag}.txt"

    pct_df.to_csv(out_file, sep="\t", index=False)

    print("\nRelevant percentages (selected datasets):")
    print(pct_df.to_string(index=False))
    print(f"\nPercentages saved to:\n  {out_file}")


if __name__ == "__main__":
    main()
