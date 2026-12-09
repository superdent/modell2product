from decimal import Decimal

from normalization import iban_checksum_valid

AMOUNT_TOLERANCE = Decimal("0.02")
TAX_TOLERANCE = Decimal("0.05")
RELATIVE_TAX_TOLERANCE = Decimal("0.001")


def amount(values: dict, name: str) -> Decimal | None:
    value = values.get(name)
    return abs(Decimal(value)) if value is not None else None


def net_plus_tax_equals_total(net: Decimal | None, tax: Decimal | None, total: Decimal | None) -> bool | None:
    if net is None or tax is None or total is None:
        return None
    return abs(net + tax - total) <= AMOUNT_TOLERANCE


def tax_matches_rates(net: Decimal | None, tax: Decimal | None, rates: list[str] | None) -> bool | None:
    if net is None or tax is None or not rates or net == 0:
        return None
    percentages = [Decimal(rate) for rate in rates]
    tolerance = TAX_TOLERANCE + net * RELATIVE_TAX_TOLERANCE
    lowest = net * min(percentages) / 100 - tolerance
    highest = net * max(percentages) / 100 + tolerance
    return lowest <= tax <= highest


def check(values: dict) -> dict[str, bool | None]:
    net, tax, total = amount(values, "net_amount"), amount(values, "tax_amount"), amount(values, "total_amount")
    iban = values.get("iban")
    return {
        "net_plus_tax_equals_total": net_plus_tax_equals_total(net, tax, total),
        "tax_matches_rates": tax_matches_rates(net, tax, values.get("tax_rates")),
        "iban_checksum_valid": iban_checksum_valid(iban) if iban else None,
    }
