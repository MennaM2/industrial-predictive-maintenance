"""Dataset loaders. Raw files must be placed in data/raw/ (see data/README)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Settings, get_settings
from src.data.schema import AI4I_RAW_TO_SNAKE, CMAPSS_COLUMNS
from src.data.validation import validate_ai4i_raw, validate_cmapss_frame
from src.logging_setup import get_logger

logger = get_logger(__name__)


def load_ai4i(settings: Settings | None = None, path: Path | None = None) -> pd.DataFrame:
    """Load AI4I 2020, validate the raw schema, and rename columns to snake_case."""
    settings = settings or get_settings()
    csv_path = path or settings.paths.raw_data / settings.ai4i.filename
    if not csv_path.exists():
        raise FileNotFoundError(
            f"AI4I file not found: {csv_path}. Run `python scripts/download_ai4i.py` "
            "or download it manually from "
            "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
        )
    raw = pd.read_csv(csv_path)
    validate_ai4i_raw(raw)
    return raw.rename(columns=AI4I_RAW_TO_SNAKE)


def load_cmapss(
    subset: str = "FD001", settings: Settings | None = None, raw_dir: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load NASA C-MAPSS train/test files and the ground-truth RUL of the test engines.

    Expects train_FDxxx.txt, test_FDxxx.txt, RUL_FDxxx.txt inside the raw data folder
    (they may be in a ``CMAPSSData`` sub-folder).
    """
    settings = settings or get_settings()
    base = raw_dir or settings.paths.raw_data
    for candidate in (base, base / "CMAPSSData"):
        if (candidate / f"train_{subset}.txt").exists():
            base = candidate
            break
    else:
        raise FileNotFoundError(
            f"train_{subset}.txt not found under {base}. Download the NASA C-MAPSS "
            "turbofan dataset (NASA Prognostics Data Repository) and unzip it into data/raw/."
        )

    def _read(name: str) -> pd.DataFrame:
        return pd.read_csv(base / name, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)

    train_df = _read(f"train_{subset}.txt")
    test_df = _read(f"test_{subset}.txt")
    validate_cmapss_frame(train_df, f"train_{subset}")
    validate_cmapss_frame(test_df, f"test_{subset}")
    rul_truth = pd.read_csv(base / f"RUL_{subset}.txt", header=None, names=["rul"])["rul"]
    rul_truth.index = pd.Index(sorted(test_df["unit"].unique()), name="unit")
    logger.info(
        "Loaded C-MAPSS %s: %d train engines, %d test engines",
        subset, train_df["unit"].nunique(), test_df["unit"].nunique(),
    )
    return train_df, test_df, rul_truth
