import pytest

from field_extraction import keyword_hits


def fields_of(words: list[str]) -> list[str | None]:
    hits = keyword_hits(words)
    return [next((field for field, values in hits.items() if values[index]), None) for index in range(len(words))]


@pytest.mark.parametrize("words, expected", [
    (["Customer", "No.", "12345"], ["customer_number", "customer_number", None]),
    (["Invoice", "No.", "4711"], ["document_number", "document_number", None]),
    (["Rech.-Nr.", "4711"], ["document_number", None]),
    (["Mandanten-Nr.", "0815"], ["customer_number", None]),
    (["Umsatzsteuerbetrag", "32,34"], ["tax_amount", None]),
    (["Gesamtrechnungsbetrag", "202,54"], ["total_amount", None]),
    (["Leistungsdatum", "28.08.2025"], [None, None]),
    (["Steuernummer", "201/113/40209"], [None, None]),
])
def test_keyword_hits(words, expected):
    assert fields_of(words) == expected
