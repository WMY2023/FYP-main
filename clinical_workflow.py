import re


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
