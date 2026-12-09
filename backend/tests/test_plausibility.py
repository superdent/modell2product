from decimal import Decimal

import pytest

from plausibility import check, net_plus_tax_equals_total, tax_matches_rates


@pytest.mark.parametrize("net, tax, total, expected", [
    ("100.00", "19.00", "119.00", True),
    ("100.00", "19.00", "120.00", False),
    ("100.00", None, "119.00", None),
])
def test_net_plus_tax_equals_total(net, tax, total, expected):
    values = [Decimal(value) if value else None for value in (net, tax, total)]
    assert net_plus_tax_equals_total(*values) is expected


@pytest.mark.parametrize("net, tax, rates, expected", [
    ("100.00", "19.00", ["19"], True),
    ("100.00", "7.00", ["19"], False),
    ("473.00", "56.87", ["7", "19"], True),
    ("473.00", "100.00", ["7", "19"], False),
    ("100.00", "19.00", None, None),
    ("0.00", "0.00", ["19"], None),
])
def test_tax_matches_rates(net, tax, rates, expected):
    assert tax_matches_rates(Decimal(net), Decimal(tax), rates) is expected


def test_check_uses_absolute_amounts_and_iban():
    values = {"net_amount": "-100.00", "tax_amount": "-19.00", "total_amount": "-119.00", "tax_rates": ["19"],
              "iban": "DE88200800000970375700"}
    assert check(values) == {"net_plus_tax_equals_total": True, "tax_matches_rates": True, "iban_checksum_valid": True}


def test_check_without_values():
    assert check({}) == {"net_plus_tax_equals_total": None, "tax_matches_rates": None, "iban_checksum_valid": None}
