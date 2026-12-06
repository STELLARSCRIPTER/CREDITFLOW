import pandas as pd
import pytest

from creditflow.data.loader import _parse_loan_id


def test_parse_loan_id_drops_footer_rows():
    s = pd.Series([
        "12345", "67890",
        "Total amount funded in policy code 1: 6417608175",
        "Total amount funded in policy code 2: 1944088810",
    ])
    out = _parse_loan_id(s)
    assert out.dtype.name == "Int64"
    assert out.iloc[0] == 12345
    assert out.iloc[1] == 67890
    assert out.iloc[2] is pd.NA
    assert out.iloc[3] is pd.NA