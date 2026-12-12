import pandas as pd
import pytest

from churn_prediction.data import SchemaError, clean_telco_data, validate_telco_dataframe


def test_clean_telco_data_converts_blank_total_charges_to_nan():
    cleaned = clean_telco_data(pd.DataFrame({"TotalCharges": [" ", "29.85"]}))

    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[1, "TotalCharges"] == 29.85


def test_validate_dataframe_reports_missing_columns():
    with pytest.raises(SchemaError, match="missing required columns"):
        validate_telco_dataframe(pd.DataFrame({"Churn": ["Yes"]}))
