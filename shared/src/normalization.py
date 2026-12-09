import re
from datetime import date
from decimal import Decimal, InvalidOperation

CURRENCY = re.compile(r"EUR|USD|CHF|GBP|[€$£]", re.IGNORECASE)
AMOUNT = re.compile(r"[-(]?(\d[\d.,']*)[-)]?")
PERCENT = re.compile(r"(\d{1,3}(?:[.,]\d{1,4})?)\s*%")
PERCENT_VALUE = re.compile(r"\d{1,3}(?:[.,]\d{1,4})?")
IBAN = re.compile(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}")
IBAN_LENGTHS = {
    "AT": 20, "BE": 16, "CH": 21, "CZ": 24, "DE": 22, "DK": 18, "ES": 24, "FI": 18, "FR": 27, "GB": 22, "IE": 22,
    "IT": 27, "LI": 21, "LU": 20, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "SE": 24,
}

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
MONTH_DAY_YEAR = re.compile(r"([^\W\d_]+)[\s./-]*(\d{1,2})(?:st|nd|rd|th)?(?:[\s,./-]+(\d{2})|[\s,./-]*(\d{4}))")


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
        name, day, short_year, long_year = match.groups()
        if month := MONTH_NUMBERS.get(name.casefold()):
            candidates.append((int(short_year or long_year), month, int(day)))
    return {value for candidate in candidates if (value := _date(*candidate)) is not None}


def normalize_identifier(text: str) -> str:
    return re.sub(r"\s+", "", text).strip(".,;:()#").casefold()


def parse_percent(text: str) -> Decimal | None:
    cleaned = text.replace(" ", "")
    match = PERCENT.search(cleaned)
    number = match.group(1) if match else (cleaned if PERCENT_VALUE.fullmatch(cleaned) else None)
    if number is None:
        return None
    return Decimal(number.replace(",", "."))


def format_percent(value: Decimal) -> str:
    return f"{value.normalize():f}"


def normalize_iban(text: str) -> str:
    compact = re.sub(r"[^0-9A-Za-z]", "", text).upper()
    return compact[4:] if compact.startswith("IBAN") else compact


def is_iban(text: str) -> bool:
    if IBAN.fullmatch(text) is None:
        return False
    return len(text) == IBAN_LENGTHS.get(text[:2])


def iban_checksum_valid(text: str) -> bool:
    rearranged = text[4:] + text[:4]
    return int("".join(str(int(character, 36)) for character in rearranged)) % 97 == 1
