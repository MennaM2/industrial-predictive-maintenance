import pandas as pd
import pytest

from src.data.schema import AI4I_RAW_TO_SNAKE
from src.data.validation import SchemaValidationError, SensorReading, validate_ai4i_raw
from src.preprocessing.cleaning import clean_ai4i, iqr_outlier_report
from tests.conftest import make_ai4i_frame


def _raw_from_snake(df: pd.DataFrame) -> pd.DataFrame:
    inverse = {v: k for k, v in AI4I_RAW_TO_SNAKE.items()}
    raw = df.rename(columns=inverse)
    for flag in ("TWF", "HDF", "PWF", "OSF", "RNF"):
        raw[flag] = 0
    return raw


def test_validate_accepts_valid_frame():
    report = validate_ai4i_raw(_raw_from_snake(make_ai4i_frame(200)))
    assert report["n_rows"] == 200


def test_validate_rejects_missing_column():
    raw = _raw_from_snake(make_ai4i_frame(50)).drop(columns=["Torque [Nm]"])
    with pytest.raises(SchemaValidationError):
        validate_ai4i_raw(raw)


def test_validate_rejects_non_binary_target():
    raw = _raw_from_snake(make_ai4i_frame(50))
    raw.loc[0, "Machine failure"] = 2
    with pytest.raises(SchemaValidationError):
        validate_ai4i_raw(raw)


def test_clean_drops_duplicates_and_nans_but_keeps_ids_irrelevant():
    df = make_ai4i_frame(100)
    duplicate = df.iloc[[0]].copy()
    duplicate["udi"] = 9999
    duplicate["product_id"] = "dup"
    with_nan = df.iloc[[1]].copy()
    with_nan["udi"] = 10000
    with_nan["torque_nm"] = float("nan")
    messy = pd.concat([df, duplicate, with_nan], ignore_index=True)
    cleaned = clean_ai4i(messy)
    assert len(cleaned) == 100
    assert cleaned["torque_nm"].notna().all()


def test_outlier_report_has_row_per_column():
    df = make_ai4i_frame(300)
    report = iqr_outlier_report(df, ["torque_nm", "tool_wear_min"])
    assert list(report["column"]) == ["torque_nm", "tool_wear_min"]


def test_sensor_reading_schema_rejects_bad_values():
    good = dict(machine_id="M001", cycle=1, product_type="M", air_temperature_k=300,
                process_temperature_k=310, rotational_speed_rpm=1500, torque_nm=40,
                tool_wear_min=10, vibration_mm_s=2, pressure_bar=6)
    SensorReading(**good)
    with pytest.raises(ValueError):
        SensorReading(**{**good, "product_type": "X"})
    with pytest.raises(ValueError):
        SensorReading(**{**good, "air_temperature_k": 900})
