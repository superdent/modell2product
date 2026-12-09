import re
from collections import Counter
from decimal import Decimal
from functools import lru_cache

import numpy as np
import pandas as pd

from normalization import (CURRENCY, MONTH_NUMBERS, PERCENT_VALUE, format_percent, iban_checksum_valid, is_iban, normalize_identifier,
                           normalize_iban, parse_amount, parse_annotated_amount, parse_dates, parse_percent)

NO_KEYWORD = 1000
KEYWORDS = {
    "document_number": {"invoice", "inv", "bill", "rechnung", "rechnungsnummer", "rechnungsnr", "rechnr", "rgnr",
                        "renr", "facture", "numéro", "order", "po", "bestellung", "bestellnummer", "bestellnr",
                        "auftrag", "auftragsnummer", "auftragsnr", "beleg", "belegnummer", "belegnr",
                        "dokumentnummer", "fakturanummer", "gutschrift", "gutschriftnummer", "gutschriftsnummer",
                        "credit"},
    "date": {"date", "datum", "dated", "issued", "rechnungsdatum", "belegdatum", "bestelldatum", "ausstellungsdatum",
             "rechnungstag"},
    "total_amount": {"total", "gesamt", "gesamtbetrag", "gesamtsumme", "amount", "due", "betrag", "summe", "endsumme",
                     "brutto", "bruttobetrag", "zahlbetrag", "endbetrag", "rechnungsbetrag", "balance", "pay", "ttc"},
    "tax_amount": {"tax", "vat", "mwst", "ust", "umsatzsteuer", "mehrwertsteuer", "steuer", "steuerbetrag",
                   "umsatzsteuerbetrag", "mehrwertsteuerbetrag", "mwstbetrag", "ustbetrag", "tva", "gst", "hst"},
    "customer_number": {"customer", "client", "buyer", "account", "acct", "kunde", "kunden", "kundennummer",
                        "kundennr", "kdnr", "käufer", "debitor", "debitorennummer", "debitornr", "mandant",
                        "mandanten", "mandantennummer", "mandantennr", "versicherungsnummer",
                        "versicherungsscheinnummer", "versicherungsscheinnr", "versichertennummer", "policennummer",
                        "vertragsnummer", "vertragsnr", "vertragskonto", "vertragskontonummer", "mitgliedsnummer",
                        "mitgliedsnr", "patientennummer"},
    "net_amount": {"net", "netto", "nettobetrag", "nettosumme", "nettowert", "gesamtnetto", "nettogesamt",
                   "nettorechnungsbetrag", "warenwert", "subtotal", "zwischensumme", "ht"},
}
GENERIC_KEYWORDS = {"no", "nr", "number", "nummer", "num", "ref", "reference", "id"}
KEYWORD_FIELDS = {keyword: field for field, keywords in KEYWORDS.items() for keyword in keywords}
SUFFIX_MIN_LENGTH = 7
SHORT_SUFFIXES = {"steuer"}
SUFFIX_KEYWORDS = sorted((item for item in KEYWORD_FIELDS.items() if len(item[0]) >= SUFFIX_MIN_LENGTH or item[0] in SHORT_SUFFIXES),
                         key=lambda item: -len(item[0]))
ALL_KEYWORDS = set().union(*KEYWORDS.values(), GENERIC_KEYWORDS)
TWO_DECIMALS = re.compile(r"\d[.,]\d{2}\)?$")
RULE_TYPES = {"percentages", "iban"}
DISCOUNT_KEYWORDS = {"skonto", "rabatt", "nachlass", "discount", "rebate", "remise", "escompte", "abzüglich"}
MAX_TAX_RATE = 30
MAX_RATE_ABOVE = 300
MAX_RATE_COLUMN = 800
RATE_WORDS = {"rate", "taxrate", "vatrate", "satz"}
TAX_STEMS = ("mwst", "ust", "steuer", "tax", "vat", "tva")
MAX_IBAN_WORDS = 9
IBAN_START = re.compile(r"[A-Z]{2}\d{2}")

CANDIDATE_FEATURES = (
    ["x0", "y0", "x1", "y1", "center_x", "center_y", "width", "height", "page", "last_page", "position", "confidence",
     "length", "span_words", "digit_share", "letter_share", "upper", "currency", "slash", "dash", "separator",
     "two_decimals", "colon_before", "words_right", "vertical_rank", "candidate_count", "repeats", "value_log",
     "value_rank", "value_max", "value_min", "amount_like", "date_like"]
    + [f"{prefix}_{field}" for field in KEYWORDS for prefix in ("keyword_left", "keyword_above", "keyword_line", "keyword_before")]
    + [f"nearest_keyword_{field}" for field in KEYWORDS]
    + ["credit_note"]
)


def token(word: str) -> str:
    return re.sub(r"[^\w]", "", word.casefold())


def has_digit(text: str) -> bool:
    return any(character.isdigit() for character in text)


def candidate_spans(words: list[str], pages: np.ndarray, field_type: str) -> list[tuple[int, int]]:
    spans = []
    for index, word in enumerate(words):
        if field_type == "amount":
            if has_digit(word) and parse_amount(word) is not None:
                spans.append((index, index + 1))
        elif field_type == "date":
            if has_digit(word) or token(word) in MONTH_NUMBERS:
                for length in (1, 2, 3):
                    end = index + length
                    if end <= len(words) and pages[end - 1] == pages[index] and parse_dates(" ".join(words[index:end])):
                        spans.append((index, end))
                        break
        elif len(normalize_identifier(word)) >= 3 and has_digit(word) and token(word) not in ALL_KEYWORDS:
            spans.append((index, index + 1))
    return spans


def same_value(field_type: str, predicted: str, annotated: str) -> bool:
    if field_type == "amount":
        expected, value = parse_annotated_amount(annotated), parse_amount(predicted)
        return expected is not None and value is not None and abs(expected) == abs(value)
    if field_type == "date":
        return not parse_dates(predicted).isdisjoint(parse_dates(annotated))
    if field_type == "percentages":
        expected, value = parse_percent(annotated), parse_percent(predicted)
        return expected is not None and value is not None and expected == value
    if field_type == "iban":
        return normalize_iban(predicted) == normalize_iban(annotated)
    return normalize_identifier(predicted) == normalize_identifier(annotated)


def matches_annotation(field_type: str, predicted: str | list[str], annotations: list[dict]) -> bool:
    if field_type == "percentages":
        expected = {value for entry in annotations if (value := parse_percent(entry["text"])) is not None}
        return bool(expected) and {parse_percent(text) for text in predicted} == expected
    return any(same_value(field_type, predicted, entry["text"]) for entry in annotations)


def display_value(value: str | list[str] | None) -> str | None:
    return " | ".join(value) if isinstance(value, list) else value


def comparable_value(field_type: str, text: str):
    if field_type == "amount":
        value = parse_amount(text)
        return abs(value) if value is not None else text
    if field_type == "date":
        return frozenset(parse_dates(text))
    return normalize_identifier(text)


def numeric_value(field_type: str, text: str) -> float:
    if field_type == "amount":
        value = parse_amount(text)
        return float(abs(value)) if value is not None else np.nan
    if field_type == "date":
        dates = parse_dates(text)
        return float(min(dates).toordinal()) if dates else np.nan
    return np.nan


@lru_cache(maxsize=None)
def keyword_field(value: str) -> str | None:
    if value in KEYWORD_FIELDS:
        return KEYWORD_FIELDS[value]
    for keyword, field in SUFFIX_KEYWORDS:
        if value.endswith(keyword):
            return field
    return None


def keyword_hits(words: list[str]) -> dict[str, np.ndarray]:
    fields, previous = [], None
    for word in words:
        value = token(word)
        field = (previous or "document_number") if value in GENERIC_KEYWORDS else keyword_field(value)
        fields.append(field)
        previous = field
    return {name: np.array([field == name for field in fields], dtype=bool) for name in KEYWORDS}


def line_matrix(boxes: np.ndarray, pages: np.ndarray) -> np.ndarray:
    center_y, height = (boxes[:, 1] + boxes[:, 3]) / 2, boxes[:, 3] - boxes[:, 1]
    same_page = pages[:, None] == pages[None, :]
    return same_page & (np.abs(center_y[:, None] - center_y[None, :]) <= 0.6 * np.maximum(height[:, None], height[None, :]))


def keyword_relations(boxes: np.ndarray, pages: np.ndarray, hits: np.ndarray, same_line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = np.flatnonzero(hits)
    if len(keys) == 0:
        return np.full(len(boxes), NO_KEYWORD), np.full(len(boxes), NO_KEYWORD), np.zeros(len(boxes), dtype=bool)
    x0, y0, x1, y1 = boxes.T
    dx = x0[:, None] - x1[keys][None, :]
    left = np.where(same_line[:, keys] & (dx >= -5), np.maximum(dx, 0), NO_KEYWORD).min(axis=1)
    same_page = pages[:, None] == pages[keys][None, :]
    overlap = (x0[:, None] <= x1[keys][None, :] + 20) & (x1[:, None] >= x0[keys][None, :] - 20)
    dy = y0[:, None] - y1[keys][None, :]
    above = np.where(same_page & overlap & (dy >= -5), np.maximum(dy, 0), NO_KEYWORD).min(axis=1)
    return left, above, same_line[:, keys].any(axis=1)


def word_context(record: dict) -> dict:
    words = record["words"]
    boxes = np.array(record["bboxes"], dtype=float).reshape(-1, 4)
    pages = np.array(record["word_pages"], dtype=int)
    same_line = line_matrix(boxes, pages)
    hits = keyword_hits(words)
    return {
        "words": words,
        "boxes": boxes,
        "pages": pages,
        "confidences": np.array(record["confidences"], dtype=float),
        "same_line": same_line,
        "hits": hits,
        "relations": {field: keyword_relations(boxes, pages, field_hits, same_line) for field, field_hits in hits.items()},
        "words_right": (same_line & (boxes[None, :, 0] > boxes[:, None, 2])).sum(axis=1),
    }


def nearest_keyword(context: dict, index: int) -> list[bool]:
    distances = [min(context["relations"][field][0][index], context["relations"][field][1][index]) for field in KEYWORDS]
    nearest = int(np.argmin(distances)) if min(distances) < NO_KEYWORD else -1
    return [position == nearest for position in range(len(KEYWORDS))]


def document_candidates(context: dict, field_type: str, document_type: str) -> tuple[np.ndarray, list[tuple[int, int]], list[str]]:
    words, boxes, pages = context["words"], context["boxes"], context["pages"]
    spans = candidate_spans(words, pages, field_type)
    if not spans:
        return np.empty((0, len(CANDIDATE_FEATURES)), dtype=np.float32), [], []

    texts = [" ".join(words[start:end]) for start, end in spans]
    starts = np.array([start for start, _ in spans])
    span_boxes = np.array([[boxes[start:end, 0].min(), boxes[start:end, 1].min(), boxes[start:end, 2].max(), boxes[start:end, 3].max()]
                           for start, end in spans])
    center_x, center_y = (span_boxes[:, 0] + span_boxes[:, 2]) / 2, (span_boxes[:, 1] + span_boxes[:, 3]) / 2
    vertical_rank = pd.Series(pages[starts] * 1000 + center_y).rank(method="min").to_numpy() / len(spans)

    values = np.array([numeric_value(field_type, text) for text in texts])
    valid = ~np.isnan(values)
    value_log, value_rank = np.full(len(spans), -1.0), np.full(len(spans), -1.0)
    value_max, value_min = np.zeros(len(spans), dtype=bool), np.zeros(len(spans), dtype=bool)
    if valid.any():
        value_rank = np.where(valid, pd.Series(values).rank(ascending=False, method="min").to_numpy() / valid.sum(), -1)
        value_max = valid & (values == np.nanmax(values))
        value_min = valid & (values == np.nanmin(values))
        if field_type == "amount":
            value_log = np.where(valid, np.log10(np.nan_to_num(values) + 1), -1)
    repeats = Counter(comparable_value(field_type, text) for text in texts)

    rows = []
    for number, ((start, end), text) in enumerate(zip(spans, texts)):
        previous = words[start - 1] if start > 0 else ""
        rows.append([
            len(text), end - start, sum(map(str.isdigit, text)) / len(text), sum(map(str.isalpha, text)) / len(text),
            text.isupper(), CURRENCY.search(text) is not None or CURRENCY.fullmatch(previous) is not None,
            "/" in text, "-" in text, "." in text or "," in text, TWO_DECIMALS.search(text) is not None,
            previous.endswith(":"), context["words_right"][end - 1], vertical_rank[number], len(spans),
            repeats[comparable_value(field_type, text)], value_log[number], value_rank[number], value_max[number],
            value_min[number], parse_amount(text) is not None, bool(parse_dates(text)),
            *[value for field in KEYWORDS for value in (
                context["relations"][field][0][start], context["relations"][field][1][start],
                context["relations"][field][2][start], start > 0 and context["hits"][field][start - 1])],
            *nearest_keyword(context, start),
            document_type == "credit_note",
        ])

    geometry = np.column_stack([
        span_boxes, center_x, center_y, span_boxes[:, 2] - span_boxes[:, 0], span_boxes[:, 3] - span_boxes[:, 1],
        pages[starts], pages[starts] == pages.max(), starts / len(words),
        [context["confidences"][start:end].mean() for start, end in spans],
    ])
    return np.column_stack([geometry, np.array(rows, dtype=float)]).astype(np.float32), spans, texts


def percent_values(words: list[str], same_line: np.ndarray) -> list[tuple[int, Decimal]]:
    found = []
    for index, word in enumerate(words):
        if "%" in word:
            value = parse_percent(word)
            if value is None and index > 0 and word.strip("()") == "%" and same_line[index - 1, index]:
                value = parse_percent(words[index - 1] + "%")
                index -= 1
            if value is not None:
                found.append((index, value))
    return found


def rate_headers(words: list[str], same_line: np.ndarray, tax_line: np.ndarray) -> np.ndarray:
    percent = np.array(["%" in word and not has_digit(word) for word in words], dtype=bool)
    percent_line = same_line[:, percent].any(axis=1) if percent.any() else np.zeros(len(words), dtype=bool)
    headers = []
    for index, word in enumerate(words):
        value = token(word)
        tax_word = any(stem in value for stem in TAX_STEMS)
        rate_word = value.endswith("satz") or value in RATE_WORDS
        headers.append((percent[index] and tax_line[index]) or (rate_word and (tax_word or tax_line[index]))
                       or (tax_word and percent_line[index]))
    return np.array(headers, dtype=bool)


def column_values(context: dict, tax_line: np.ndarray) -> list[tuple[int, Decimal]]:
    words, boxes, pages, same_line = context["words"], context["boxes"], context["pages"], context["same_line"]
    headers = np.flatnonzero(rate_headers(words, same_line, tax_line))
    if len(headers) == 0:
        return []
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2
    inside = (center_x[:, None] >= boxes[headers, 0][None, :] - 10) & (center_x[:, None] <= boxes[headers, 2][None, :] + 10)
    below = boxes[:, 1][:, None] - boxes[headers, 3][None, :]
    column = (pages[:, None] == pages[headers][None, :]) & inside & (below >= -5) & (below <= MAX_RATE_COLUMN)
    found = []
    for index, word in enumerate(words):
        text = word.strip("()")
        if "%" not in word and index not in headers and column[index].any() and PERCENT_VALUE.fullmatch(text):
            found.append((index, parse_percent(text)))
    return found


def tax_rates(context: dict) -> list[str] | None:
    words, same_line = context["words"], context["same_line"]
    tax_hits = context["hits"]["tax_amount"]
    _, above, tax_line = context["relations"]["tax_amount"]
    discount = np.array([any(keyword in token(word) for keyword in DISCOUNT_KEYWORDS) for word in words], dtype=bool)
    discount_line = same_line[:, discount].any(axis=1) if discount.any() else np.zeros(len(words), dtype=bool)
    rates = set()
    for index, value in percent_values(words, same_line):
        letters = re.sub(r"[^a-zäöü]", "", words[index].casefold())
        near_tax = tax_line[index] or above[index] <= MAX_RATE_ABOVE or keyword_field(letters) == "tax_amount" or tax_hits[index]
        if near_tax and not discount_line[index] and 0 <= value <= MAX_TAX_RATE:
            rates.add(value)
    for index, value in column_values(context, tax_line):
        if not discount_line[index] and 0 <= value <= MAX_TAX_RATE:
            rates.add(value)
    return [format_percent(value) for value in sorted(rates)] or None


def iban_candidates(context: dict) -> list[tuple[int, str]]:
    words, pages, same_line = context["words"], context["pages"], context["same_line"]
    found = []
    for start, word in enumerate(words):
        if IBAN_START.match(normalize_iban(word)) is None:
            continue
        text, best = "", None
        for end in range(start, min(start + MAX_IBAN_WORDS, len(words))):
            if pages[end] != pages[start] or not same_line[start, end]:
                break
            text += normalize_iban(words[end])
            if is_iban(text):
                best = text
        if best is not None:
            found.append((start, best))
    return found


def iban(context: dict) -> str | None:
    words, same_line = context["words"], context["same_line"]
    keyword = np.array(["iban" in word.casefold() for word in words], dtype=bool)
    keyword_line = same_line[:, keyword].any(axis=1) if keyword.any() else np.zeros(len(words), dtype=bool)
    candidates = iban_candidates(context)
    candidates = [item for item in candidates if keyword_line[item[0]] or iban_checksum_valid(item[1])]
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda item: (not keyword_line[item[0]], not iban_checksum_valid(item[1]), item[0]))
    return ranked[0][1]


RULES = {"percentages": tax_rates, "iban": iban}


def extract_fields(bundle: dict, record: dict, spec: dict) -> dict[str, str | list[str] | None]:
    result = {field["name"]: None for field in spec["fields"]}
    if not record["words"]:
        return result
    context = word_context(record)
    for field in spec["fields"]:
        if field["type"] in RULE_TYPES:
            result[field["name"]] = RULES[field["type"]](context)
            continue
        model = bundle["models"].get(field["name"])
        if model is None:
            continue
        matrix, _, texts = document_candidates(context, field["type"], record["document_type"])
        if not texts:
            continue
        scores = model.predict_proba(matrix)[:, list(model.classes_).index(True)]
        best = int(scores.argmax())
        if scores[best] >= bundle["thresholds"][field["name"]]:
            result[field["name"]] = texts[best]
    return result


def model_fields(spec: dict) -> list[dict]:
    return [field for field in spec["fields"] if field["type"] not in RULE_TYPES]
