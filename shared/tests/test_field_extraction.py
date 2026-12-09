import pytest

from field_extraction import iban, keyword_hits, matches_annotation, tax_rates, word_context


def fields_of(words: list[str]) -> list[str | None]:
    hits = keyword_hits(words)
    return [next((field for field, values in hits.items() if values[index]), None) for index in range(len(words))]


def context_of(lines: list[list[str]]) -> dict:
    words, boxes = [], []
    for row, line in enumerate(lines):
        for column, word in enumerate(line):
            words.append(word)
            boxes.append([100 * column, 40 * row, 100 * column + 80, 40 * row + 20])
    return word_context({"words": words, "bboxes": boxes, "word_pages": [0] * len(words), "confidences": [90] * len(words)})


@pytest.mark.parametrize("words, expected", [
    (["Customer", "No.", "12345"], ["customer_number", "customer_number", None]),
    (["Invoice", "No.", "4711"], ["document_number", "document_number", None]),
    (["Rech.-Nr.", "4711"], ["document_number", None]),
    (["Mandanten-Nr.", "0815"], ["customer_number", None]),
    (["Umsatzsteuerbetrag", "32,34"], ["tax_amount", None]),
    (["Gesamtrechnungsbetrag", "202,54"], ["total_amount", None]),
    (["Leistungsdatum", "28.08.2025"], [None, None]),
    (["Steuernummer", "201/113/40209"], [None, None]),
    (["Versicherungssteuer", "19,00"], ["tax_amount", None]),
    (["Nettobetrag", "100,00"], ["net_amount", None]),
    (["Gesamtnettobetrag", "100,00"], ["net_amount", None]),
])
def test_keyword_hits(words, expected):
    assert fields_of(words) == expected


def test_tax_rates_on_tax_lines():
    context = context_of([
        ["Nettobetrag", "100,00"],
        ["zzgl.", "19%", "MwSt.", "15,20"],
        ["zzgl.", "7", "%", "USt.", "0,70"],
    ])
    assert tax_rates(context) == ["7", "19"]


def test_tax_rates_ignore_discount():
    context = context_of([
        ["MwSt.", "19%", "19,00"],
        ["2%", "Skonto", "bei", "Zahlung", "in", "10", "Tagen"],
    ])
    assert tax_rates(context) == ["19"]


def test_tax_rates_without_tax_keyword():
    assert tax_rates(context_of([["Rabatt", "10%"], ["Summe", "90,00"]])) is None


def test_tax_rates_from_column():
    context = context_of([
        ["Artikel", "Menge", "MwSt", "%", "Betrag"],
        ["Zucker", "2", "7,0", "-", "3,00"],
        ["Seife", "1", "19,0", "-", "2,00"],
    ])
    assert tax_rates(context) == ["7", "19"]


def test_iban_followed_by_comma():
    context = context_of([["IBAN", "DE75123456780000001234,", "BIC", "WELADED1MST"]])
    assert iban(context) == "DE75123456780000001234"


def test_iban_rejects_unknown_country_and_unmarked_numbers():
    context = context_of([["Item", "US12ABCDEFGHIJKLMNO"], ["Ref", "DE12123456781234567890"]])
    assert iban(context) is None


def test_iban_from_groups():
    context = context_of([["IBAN:", "DE88", "2008", "0000", "0970", "3757", "00", "BIC:", "DRESDEFF200"]])
    assert iban(context) == "DE88200800000970375700"


def test_iban_prefers_keyword_line():
    context = context_of([
        ["Konto", "GB57CITI18500810491969"],
        ["IBAN", "DE88200800000970375700"],
    ])
    assert iban(context) == "DE88200800000970375700"


def test_matches_annotation_percentages():
    annotations = [{"text": "19.00"}, {"text": "7.00"}, {"text": "19"}]
    assert matches_annotation("percentages", ["7", "19"], annotations)
    assert not matches_annotation("percentages", ["19"], annotations)
