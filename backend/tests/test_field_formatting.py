import pytest

from field_formatting import format_amount, format_date, format_fields


@pytest.mark.parametrize("text, order, expected", [
    ("05/04/99", "MDY", "1999-05-04"),
    ("05/04/99", "DMY", "1999-04-05"),
    ("05.04.99", "MDY", "1999-04-05"),
    ("05-04-2020", "MDY", "2020-05-04"),
    ("25/09/26", "MDY", "2026-09-25"),
    ("2026/09/25", "MDY", "2026-09-25"),
    ("2026-09-25", "DMY", "2026-09-25"),
    ("20260925", "MDY", "2026-09-25"),
    ("Nov-30-99", "MDY", "1999-11-30"),
    ("12/31/68", "MDY", "2068-12-31"),
    ("12/31/69", "MDY", "1969-12-31"),
])
def test_format_date(text, order, expected):
    assert format_date(text, order) == (expected, None)


@pytest.mark.parametrize("text, reason", [
    ("31/02/2020", "ungültig"),
    ("May 2020", "nicht lesbar"),
])
def test_format_date_without_value(text, reason):
    value, note = format_date(text, "MDY")
    assert value is None
    assert reason in note


@pytest.mark.parametrize("text, expected", [
    ("$1,706.98", "1706.98"),
    ("1.234,56", "1234.56"),
    ("21000", "21000.00"),
])
def test_format_amount(text, expected):
    assert format_amount(text) == (expected, None)


def test_format_amount_unreadable():
    value, note = format_amount("abc")
    assert value is None
    assert "nicht lesbar" in note


def test_format_fields():
    spec = {"fields": [
        {"name": "document_number", "type": "identifier"},
        {"name": "date", "type": "date"},
        {"name": "total_amount", "type": "amount"},
        {"name": "tax_amount", "type": "amount"},
        {"name": "customer_number", "type": "identifier"},
        {"name": "net_amount", "type": "amount"},
        {"name": "tax_rates", "type": "percentages"},
        {"name": "iban", "type": "iban"},
    ]}
    texts = {"document_number": "#INV-1:", "date": "05.04.99", "total_amount": "$10.00",
             "tax_amount": None, "customer_number": "abc", "net_amount": "8,40", "tax_rates": ["7", "19"],
             "iban": "DE88200800000970375700"}
    values, notes = format_fields(texts, spec, "MDY")
    assert values == {"document_number": "INV-1", "date": "1999-04-05", "total_amount": "10.00",
                      "tax_amount": None, "customer_number": "abc", "net_amount": "8.40", "tax_rates": ["7", "19"],
                      "iban": "DE88200800000970375700"}
    assert notes == []
