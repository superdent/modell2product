import re
from datetime import date

from settings import DATE_ORDER

from normalization import parse_amount, parse_dates

YEAR_FIRST = re.compile(r"(\d{4})[./-](\d{1,2})[./-](\d{1,2})")
YEAR_LAST = re.compile(r"(\d{1,2})([./-])(\d{1,2})\2(\d{2}|\d{4})")
STRIP = " .,;:()"


def full_year(year: int) -> int:
    if year >= 100:
        return year
    return 1900 + year if year >= 69 else 2000 + year


def valid_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def format_date(text: str, order: str) -> tuple[str | None, str | None]:
    cleaned = text.strip(STRIP)
    if match := YEAR_FIRST.fullmatch(cleaned):
        value = valid_date(*map(int, match.groups()))
        return (value.isoformat(), None) if value else (None, f"Datum '{text}' ungültig")
    if match := YEAR_LAST.fullmatch(cleaned):
        first, separator, second, year = match.groups()
        year = full_year(int(year))
        day_first = valid_date(year, int(second), int(first))
        month_first = valid_date(year, int(first), int(second))
        if day_first and month_first:
            value = day_first if separator == "." or order == "DMY" else month_first
        else:
            value = day_first or month_first
        return (value.isoformat(), None) if value else (None, f"Datum '{text}' ungültig")
    dates = parse_dates(cleaned)
    if len(dates) == 1:
        value = dates.pop()
        if value.year >= 2069:
            value = value.replace(year=value.year - 100)
        return value.isoformat(), None
    if not dates:
        return None, f"Datum '{text}' nicht lesbar"
    return None, f"Datum '{text}' mehrdeutig"


def format_amount(text: str) -> tuple[str | None, str | None]:
    value = parse_amount(text)
    if value is None:
        return None, f"Betrag '{text}' nicht lesbar"
    return f"{value:.2f}", None


def format_fields(texts: dict[str, str | list[str] | None], spec: dict, order: str = DATE_ORDER) -> tuple[dict[str, str | list[str] | None], list[str]]:
    values, notes = {}, []
    for field in spec["fields"]:
        name, text = field["name"], texts.get(field["name"])
        if text is None:
            values[name] = None
            continue
        if field["type"] == "date":
            values[name], note = format_date(text, order)
        elif field["type"] == "amount":
            values[name], note = format_amount(text)
        elif field["type"] in ("percentages", "iban"):
            values[name], note = text, None
        else:
            values[name], note = text.strip(STRIP + "#"), None
        if note:
            notes.append(note)
    return values, notes
