"""Beträge, Datumsangaben und Kennungen in vergleichbare Form bringen."""

import re
from datetime import date
from decimal import Decimal, InvalidOperation

CURRENCY = re.compile(r"EUR|USD|CHF|GBP|[€$£]", re.IGNORECASE)
AMOUNT = re.compile(r"[-(]?(\d[\d.,']*)[-)]?")

MONTHS = {
    1: ("jan", "jän", "januar", "jänner", "january", "janvier"),
    2: ("feb", "fév", "fev", "februar", "february", "février", "fevrier"),
    3: ("mär", "mar", "mrz", "märz", "maerz", "march", "mars"),
    4: ("apr", "avr", "april", "avril"),
    5: ("mai", "may"),
    6: ("jun", "juni", "june", "juin"),
    7: ("jul", "juil", "juli", "july", "juillet"),
    8: ("aug", "aoû", "aou", "august", "août", "aout"),
    9: ("sep", "sept", "september", "septembre"),
    10: ("okt", "oct", "oktober", "october", "octobre"),
    11: ("nov", "november", "novembre"),
    12: ("dez", "dec", "déc", "dezember", "december", "décembre"),
}
MONTH_NUMBERS = {name: number for number, names in MONTHS.items() for name in names}

ISO_DATE = re.compile(r"(\d{4})-?(\d{2})-?(\d{2})")
NUMERIC_DATE = re.compile(r"(\d{1,2})[./-](\d{1,2})[./-](\d{2}|\d{4})")
DAY_MONTH_YEAR = re.compile(r"(\d{1,2})[\s./-]*([^\W\d_]+)[\s.,/-]*(\d{2}|\d{4})")
MONTH_DAY_YEAR = re.compile(r"([^\W\d_]+)[\s.]*(\d{1,2})(?:st|nd|rd|th)?[\s,]*(\d{4})")


def parse_amount(text: str) -> Decimal | None:
    match = AMOUNT.fullmatch(CURRENCY.sub("", text).replace(" ", ""))
    if match is None:
        return None
    number = match.group(1).replace("'", "")
    position = max(number.rfind(","), number.rfind("."))
    if position >= 0 and 1 <= len(number) - position - 1 <= 2:
        integer, fraction = number[:position], number[position + 1:]
    else:
        integer, fraction = number, "0"
    integer = integer.replace(",", "").replace(".", "")
    if not integer.isdigit():
        return None
    return Decimal(f"{integer}.{fraction}")


def parse_annotated_amount(text: str) -> Decimal | None:
    try:
        return Decimal(text)
    except InvalidOperation:
        return parse_amount(text)


def _date(year: int, month: int, day: int) -> date | None:
    if year < 100:
        year += 2000
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_dates(text: str) -> set[date]:
    text = text.strip(" .,;:()")
    candidates = []
    if match := ISO_DATE.fullmatch(text):
        candidates.append(tuple(map(int, match.groups())))
    if match := NUMERIC_DATE.fullmatch(text):
        first, second, year = map(int, match.groups())
        candidates += [(year, second, first), (year, first, second)]
    if match := DAY_MONTH_YEAR.fullmatch(text):
        day, name, year = match.groups()
        if month := MONTH_NUMBERS.get(name.casefold()):
            candidates.append((int(year), month, int(day)))
    if match := MONTH_DAY_YEAR.fullmatch(text):
        name, day, year = match.groups()
        if month := MONTH_NUMBERS.get(name.casefold()):
            candidates.append((int(year), month, int(day)))
    return {value for candidate in candidates if (value := _date(*candidate)) is not None}


def normalize_identifier(text: str) -> str:
    return re.sub(r"\s+", "", text).strip(".,;:()#").casefold()
