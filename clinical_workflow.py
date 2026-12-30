import math
import re
from collections import Counter
from typing import Any


_REVIEW_CUE = re.compile(
    r"\b(?:abnormal|borderline|elevated|increased|decreased|low|high|critical|"
    r"positive|negative|out of range|flagged?)\b|\b[HL]\b|[↑↓]",
    re.IGNORECASE,
)
_RESULT_RANGE = re.compile(
    r"(?P<label>[^:\n]{1,60})[:=]\s*"
    r"(?P<value>[+-]?\d+(?:\.\d+)?)\s*(?:[A-Za-z/%µμ]+)?\s*"
    r"\([^()\n]*?(?P<low>[+-]?\d+(?:\.\d+)?)\s*[-–]\s*"
    r"(?P<high>[+-]?\d+(?:\.\d+)?)[^()\n]*\)"
)
_CONTEXT_TERMS = {
    "age": re.compile(r"\b(?:age|aged|years? old|yo)\b|年齡|歲", re.IGNORECASE),
    "symptoms or reason for testing": re.compile(
        r"\b(?:symptom|presenting complaint|indication|reason for (?:test|exam))\b|"
        r"症狀|主訴|檢查原因",
        re.IGNORECASE,
    ),
    "medical history": re.compile(
        r"\b(?:medical history|past medical|history)\b|病史", re.IGNORECASE
    ),
    "medications": re.compile(
        r"\b(?:medication|medications|drug history)\b|用藥|藥物", re.IGNORECASE
    ),
    "units or reference intervals": re.compile(
        r"\b(?:units?|reference range|normal range|reference interval)\b|"
        r"單位|參考範圍",
        re.IGNORECASE,
    ),
}
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = {
    "a", "about", "above", "after", "again", "all", "also", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "during",
    "each", "for", "from", "further", "had", "has", "have", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "may", "might", "more", "most", "must", "my", "no", "nor", "not", "of", "on",
    "once", "only", "or", "other", "our", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "will", "with", "would", "you", "your",
}


def _search_terms(text: str) -> list[str]:
    return [
        token for token in _TOKEN.findall(text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    ]


def retrieve_relevant_references(
    report: str,
    references: list[dict[str, Any]],
    max_results: int = 4,
) -> list[dict[str, Any]]:
    """Return the highest-overlap medical reference chunks using BM25 ranking."""
    query_terms = set(_search_terms(report))
    if not query_terms or not references or max_results <= 0:
        return []

    documents = [
        _search_terms(
            f"{reference.get('document_title', '')} {reference.get('chunk_text', '')}"
        )
        for reference in references
    ]
    document_frequencies = Counter(
        term for terms in documents for term in set(terms)
    )
    average_length = sum(map(len, documents)) / len(documents)
    if average_length == 0:
        return []

    ranked = []
    for index, (reference, terms) in enumerate(zip(references, documents)):
        frequencies = Counter(terms)
        score = 0.0
        for term in query_terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            inverse_frequency = math.log(
                1
                + (len(documents) - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            length_normalizer = 1.2 * (
                0.25 + 0.75 * len(terms) / average_length
            )
            score += inverse_frequency * (
                frequency * 2.2 / (frequency + length_normalizer)
            )
        if score > 0:
            ranked.append((score, index, reference))

    ranked.sort(key=lambda result: (-result[0], result[1]))
    return [
        {**reference, "retrieval_score": score}
        for score, _, reference in ranked[:max_results]
    ]


def extract_review_flags(report: str) -> list[str]:
    explicit_cues = [
        f"Review cue in report (not a diagnosis): {match.group(0)!r} "
        f'in "{line.strip()[:200]}"'
        for line in report.splitlines()
        if (match := _REVIEW_CUE.search(line))
    ][:8]
    numeric_cues = []
    for line in report.splitlines():
        for match in _RESULT_RANGE.finditer(line):
            value, low, high = (
                float(match.group(name)) for name in ("value", "low", "high")
            )
            if low <= high and not low <= value <= high:
                numeric_cues.append(
                    "Value is outside the interval printed on this report line "
                    f"(review; not a diagnosis): {line.strip()[:200]}"
                )
    flags = list(dict.fromkeys(explicit_cues + numeric_cues))[:8]
    if not flags:
        flags.append(
            "No explicit abnormal/borderline wording was detected; this does not "
            "mean the results are normal."
        )

    missing_context = [
        label for label, pattern in _CONTEXT_TERMS.items()
        if not pattern.search(report)
    ]
    if missing_context:
        flags.append(
            "Not found by a keyword check in this report: "
            + ", ".join(missing_context)
            + "."
        )
    flags.append(
        "Automated text flags are incomplete and do not replace clinician review."
    )
    return flags
