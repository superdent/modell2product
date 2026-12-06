from datetime import date
from decimal import Decimal

import pytest

from normalization import normalize_identifier, parse_amount, parse_annotated_amount, parse_dates


@pytest.mark.parametrize("text, expected", [
    ("$1,706.98", Decimal("1706.98")),
    ("1.234,56", Decimal("1234.56")),
    ("EUR 570,00", Decimal("570.00")),
    ("1,000", Decimal("1000")),
    ("(42.50)", Decimal("42.50")),
    ("3.5", Decimal("3.5")),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize("text", ["abc", "12a", ""])
def test_parse_amount_rejects_non_amounts(text):
    assert parse_amount(text) is None


def test_parse_annotated_amount_accepts_plain_and_formatted():
    assert parse_annotated_amount("1706.98") == Decimal("1706.98")
    assert parse_annotated_amount("$1,706.98") == Decimal("1706.98")


@pytest.mark.parametrize("text, expected", [
    ("2018-06-05", {date(2018, 6, 5)}),
    ("20180605", {date(2018, 6, 5)}),
    ("13/04/2020", {date(2020, 4, 13)}),
    ("Nov-30-1999", {date(1999, 11, 30)}),
    ("SEP19/00", {date(2000, 9, 19)}),
    ("February 15th, 2002", {date(2002, 2, 15)}),
    ("30-Mar-01", {date(2001, 3, 30)}),
    ("5. Juni 2018", {date(2018, 6, 5)}),
])
def test_parse_dates_unique(text, expected):
    assert parse_dates(text) == expected


def test_parse_dates_ambiguous_returns_both_readings():
    assert parse_dates("05/04/2020") == {date(2020, 4, 5), date(2020, 5, 4)}


@pytest.mark.parametrize("text", ["May 2020", "31.02.2020", "Rechnung"])
def test_parse_dates_rejects_invalid(text):
    assert parse_dates(text) == set()


@pytest.mark.parametrize("text, expected", [
    ("INV-001 23", "inv-00123"),
    ("#4711", "4711"),
    ("(A-12).", "a-12"),
])
def test_normalize_identifier(text, expected):
    assert normalize_identifier(text) == expected
