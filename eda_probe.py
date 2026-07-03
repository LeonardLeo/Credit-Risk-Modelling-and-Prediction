"""EDA inventory probe. Run before writing train.py.

Dumps the mechanical inventory of a dataframe (schema, missingness, duplicates,
cardinality, correlations, per-column uniques/counts) to files under an output
directory so you can read them and hand them to an LLM. This does the gathering;
PLAYBOOK.md PART 1 does the thinking.

Usage:
    python eda_probe.py                       # defaults to public/train.csv -> eda_out/
    python eda_probe.py path/to/data.csv out  # explicit input and output dir

Guards are included so it stays safe on non-tabular data (high-cardinality or
free-text columns, no numeric columns, etc.).
"""

import sys
from io import StringIO
from pathlib import Path

import pandas as pd

# Cap how many distinct values to dump per column, so free-text / high-cardinality
# columns do not explode into huge files.
MAX_UNIQUE_DUMP = 1000


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)


def save_series(path: Path, series: pd.Series) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(path, header=True)


def persist_eda(dataset: pd.DataFrame, output_dir: Path | str) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    buffer = StringIO()
    dataset.info(buf=buffer)

    duplicate_mask = dataset.duplicated(keep=False)
    if duplicate_mask.any():
        duplicates = (
            dataset.loc[duplicate_mask]
            .sort_values(list(dataset.columns))
            .reset_index(drop=True)
        )
    else:
        duplicates = dataset.iloc[0:0].copy()

    save_text(output_dir / "info.txt", buffer.getvalue())
    save_frame(output_dir / "head.csv", dataset.head())
    save_frame(output_dir / "tail.csv", dataset.tail())

    # mode can be empty for an all-NaN frame; guard the .iloc[0].
    mode_frame = dataset.mode()
    if not mode_frame.empty:
        save_series(output_dir / "mode.csv", mode_frame.iloc[0])

    save_frame(output_dir / "describe.csv", dataset.describe(include="all"))

    # Correlation only makes sense with >= 2 numeric columns.
    numeric = dataset.select_dtypes(include="number")
    if numeric.shape[1] >= 2:
        save_frame(output_dir / "correlation_matrix.csv", numeric.corr())

    save_series(output_dir / "distinct_count.csv", dataset.nunique())
    save_series(output_dir / "null_count.csv", dataset.isnull().sum())
    save_text(output_dir / "total_null.txt", f"{int(dataset.isnull().sum().sum())}\n")
    save_text(
        output_dir / "duplicate_row_count.txt",
        f"{int(dataset.duplicated().sum())}\n",
    )
    save_frame(output_dir / "duplicate_rows.csv", duplicates.head(1000))
    save_frame(output_dir / "null_rows.csv", dataset[dataset.isnull().any(axis=1)].head(1000))

    # Per-column uniques, capped so free-text columns do not blow up.
    unique_dir = output_dir / "unique"
    unique_dir.mkdir(parents=True, exist_ok=True)
    for column in dataset.columns:
        n = dataset[column].nunique(dropna=True)
        if n > MAX_UNIQUE_DUMP:
            save_text(
                unique_dir / f"{column}.txt",
                f"{n} distinct values (over cap {MAX_UNIQUE_DUMP}); not dumped.\n",
            )
            continue
        pd.Series(dataset[column].dropna().unique(), name=column).to_csv(
            unique_dir / f"{column}.csv", index=False
        )

    # Value counts for low-cardinality discrete columns (numeric or categorical).
    counts_dir = output_dir / "value_counts"
    counts_dir.mkdir(parents=True, exist_ok=True)
    for column in dataset.columns:
        if dataset[column].nunique(dropna=True) <= MAX_UNIQUE_DUMP:
            dataset[column].value_counts(dropna=False).to_csv(
                counts_dir / f"{column}.csv", header=True
            )


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("public/train.csv")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("eda_out")
    frame = pd.read_csv(src)
    persist_eda(frame, out)
    print(f"Wrote EDA inventory for {src} to {out}/")


if __name__ == "__main__":
    main()
