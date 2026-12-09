import numpy as np

from field_extraction import (NO_KEYWORD, RULE_TYPES, RULES, TWO_DECIMALS, has_digit, keyword_hits, keyword_relations,
                              line_matrix, word_context)
from normalization import normalize_identifier, parse_amount, parse_dates

MAX_DISTANCE = 400


def matches_type(field_type: str, text: str) -> bool:
    if field_type == "amount":
        return TWO_DECIMALS.search(text) is not None and parse_amount(text) is not None
    if field_type == "date":
        return bool(parse_dates(text))
    return has_digit(text) and len(normalize_identifier(text)) >= 3 and TWO_DECIMALS.search(text) is None and not parse_dates(text)


def baseline_fields(record: dict, spec: dict) -> dict[str, str | list[str] | None]:
    words = record["words"]
    if not words:
        return {field["name"]: None for field in spec["fields"]}
    boxes = np.array(record["bboxes"], dtype=float).reshape(-1, 4)
    pages = np.array(record["word_pages"], dtype=int)
    same_line = line_matrix(boxes, pages)
    hits = keyword_hits(words)
    context = word_context(record) if any(field["type"] in RULE_TYPES for field in spec["fields"]) else None
    result = {}
    for field in spec["fields"]:
        name, field_type = field["name"], field["type"]
        if field_type in RULE_TYPES:
            result[name] = RULES[field_type](context)
            continue
        left, above, _ = keyword_relations(boxes, pages, hits[name], same_line)
        best, best_distance = None, NO_KEYWORD
        for index in range(len(words)):
            distance = min(left[index], 2 * above[index])
            if distance >= min(best_distance, MAX_DISTANCE) or hits[name][index]:
                continue
            for length in ((1, 2, 3) if field_type == "date" else (1,)):
                text = " ".join(words[index:index + length])
                if pages[min(index + length, len(words)) - 1] == pages[index] and matches_type(field_type, text):
                    best, best_distance = text, distance
                    break
        result[name] = best
    return result
