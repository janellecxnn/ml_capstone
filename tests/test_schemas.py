from datetime import datetime

import pytest
from pydantic import ValidationError

from api.schemas import Transaction
from tests.conftest import TX


def test_valid_transaction_parses():
    tx = Transaction(**TX)
    assert tx.trans_time == datetime(2026, 12, 9, 2, 14)


def test_masked_card_number_allowed():
    assert Transaction(**{**TX, "cc_num": "4532xxxxxxxx1234"}).cc_num == "4532xxxxxxxx1234"


def test_integer_card_number_becomes_text():
    # pandas reads Sparkov's cc_num as an int
    assert Transaction(**{**TX, "cc_num": 2703186189652095}).cc_num == "2703186189652095"


def test_timezone_converted_to_utc():
    tx = Transaction(**{**TX, "trans_time": "2026-12-09T10:14:00+08:00"})
    assert tx.trans_time == datetime(2026, 12, 9, 2, 14)


@pytest.mark.parametrize("field,value", [
    ("amount", -5),
    ("amount", 0),
    ("amount", "lots"),
    ("cust_lat", 91),
    ("merch_long", -181),
    ("trans_time", "yesterday"),
    ("cc_num", "abcd-1234"),
    ("trans_id", ""),
])
def test_bad_values_rejected(field, value):
    with pytest.raises(ValidationError):
        Transaction(**{**TX, field: value})


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        Transaction(**TX, ammount=5)


def test_missing_field_rejected():
    data = dict(TX)
    del data["merchant"]
    with pytest.raises(ValidationError):
        Transaction(**data)
