"""Paragraph-level segmentation and per-paragraph ("component") tags.

Segmentation
  * PDFs: PyMuPDF text blocks are the laid-out paragraphs; tiny blocks are merged, very long ones are
    split at sentence boundaries, and section headings ("2 Related Work", "Results") are carried forward.
  * Flat text (papers stored without layout): sentence-aligned units of about one paragraph, with
    section headings detected inline. Units never cut a sentence in half.

Tags per paragraph (stored with the paragraph, searched through a bitmask index in PaperDB)
  section:<name>   abstract | introduction | background | method | experiment | results | discussion |
                   conclusion | references | appendix | acknowledgments | body
  has:<feature>    numbers (values with units) | equation | table | definition | list | citation
  q:<type>         question types the paragraph can answer: factual | comparative | causal |
                   procedural | predictive
"""

import re

PARA_TARGET = 900     # characters per unit when re-segmenting flat text
PARA_MIN = 250        # blocks shorter than this are merged with the next one
PARA_MAX = 1600       # blocks longer than this are split at sentence boundaries

SECTIONS = [  # (section tag, heading pattern)
    ("abstract", r"abstract"),
    ("introduction", r"introduction|motivation"),
    ("background", r"background|related work|preliminar|literature review|state of the art"),
    ("method", r"method|methodology|approach|model|design|system description|architecture|proposed|framework"),
    ("experiment", r"experiment|experimental setup|setup|implementation|dataset|simulation|materials and methods"),
    ("results", r"results?|evaluation|performance|analysis|benchmark"),
    ("discussion", r"discussion|limitations|ablation"),
    ("conclusion", r"conclusions?|summary|outlook|future work|concluding remarks"),
    ("acknowledgments", r"acknowledg"),
    ("references", r"references|bibliography"),
    ("appendix", r"appendix|supplementary"),
]
_HEADING = re.compile(
    r"^\s*(?:(?:\d+|[IVX]+|[A-Z])(?:\.\d+)*\.?\s+)?(" + "|".join(p for _, p in SECTIONS) + r")\b[\w ,:\-]{0,50}$",
    re.IGNORECASE)
_INLINE_HEADING = re.compile(
    r"(?:^|[.!?]\s+)(?:\d+(?:\.\d+)*\.?\s+)(" + "|".join(p for _, p in SECTIONS) + r")\b", re.IGNORECASE)
_HYPHEN_BREAK = re.compile(r"(\w)- (?=[a-z])")  # "investigat- ing" (line-break hyphenation)
MIN_LEN = 40
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

_UNITS = (r"(?:%|°C|K|MeV|keV|GeV|eV|mA|A|V|kV|MV|W|kW|MW|GW|Hz|kHz|MHz|GHz|m|cm|mm|µm|um|nm|km|s|ms|µs|"
          r"min|h|days?|years?|kg|g|mg|t|l|L|l/s|L/s|m3|m\^3|m²|m2|Pa|kPa|MPa|bar|dpa|Bq|Sv|mSv|µSv|Gy|"
          r"n/cm2|cm-2|s-1|params?|M|B|GB|MB|tokens?|epochs?)")
FEATURES = {
    "numbers": re.compile(r"\d+(?:\.\d+)?\s?(?:×\s?10\^?-?\d+\s?)?" + _UNITS + r"\b"),
    "equation": re.compile(r"(?:\\frac|\\sum|\\int|∑|∫|≈|≤|≥|=\s*[-\d(\\a-zA-Z]|\bEq\.\s?\(?\d)"),
    "table": re.compile(r"(?:^Table \d|\|.*\|.*\|)"),
    "definition": re.compile(r"(?:\b[A-Z][\w\- ]{3,60}\s\([A-Z][A-Za-z0-9\-]{1,10}\)|\bis defined as\b|\brefers to\b|"
                             r"\bwe define\b|\bdenotes\b|\bis called\b|\bknown as\b)"),
    "list": re.compile(r"(?:(?:^|\s)(?:\(?[a-d1-9]\)|•|-\s)\s?\w.*){3,}"),
    "citation": re.compile(r"(?:\[\d+(?:[,–-]\s?\d+)*\]|\(\w+ et al\.,? \d{4}\))"),
}
QUESTION_CUES = {
    "comparative": re.compile(r"\b(compared (?:to|with)|whereas|unlike|in contrast|outperform\w*|better than|worse than|"
                              r"higher than|lower than|more than|less than|versus|vs\.?|differ\w*|similar to)\b", re.I),
    "causal": re.compile(r"\b(because|due to|therefore|thus|hence|leads? to|results? in|caus\w+|since|owing to|"
                         r"consequently|as a result|explain\w*|reason)\b", re.I),
    "procedural": re.compile(r"\b(step|procedure|calculat\w+|comput\w+|algorithm|formula|equation|is given by|"
                             r"we (?:first|then)|estimat\w+|derive\w*|obtained by)\b", re.I),
    "predictive": re.compile(r"\b(if|would|could|expected|predict\w*|will|assum\w+|scenario|should|projected|"
                             r"in the future|planned)\b", re.I),
}


def _section_of(heading: str) -> str | None:
    h = heading.lower()
    for tag, pattern in SECTIONS:
        if re.search(r"\b(?:" + pattern + r")", h):
            return tag
    return None


def _split_long(text: str, max_len: int = PARA_MAX) -> list[str]:
    if len(text) <= max_len:
        return [text]
    out, current = [], ""
    for sentence in _SENT_SPLIT.split(text):
        if current and len(current) + len(sentence) + 1 > PARA_TARGET:
            out.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        out.append(current)
    return out


def paragraphs_from_pdf(doc) -> list[tuple[str, str]]:
    """(section, paragraph) pairs from a PyMuPDF document, in reading order."""
    out, section, pending = [], "body", ""
    for page in doc:
        for block in page.get_text("blocks"):
            if block[6] != 0:  # image block
                continue
            text = _HYPHEN_BREAK.sub(r"\1", " ".join(block[4].split()))
            if not text:
                continue
            if len(text) < 90 and _HEADING.match(text):
                if pending:
                    out += [(section, p) for p in _split_long(pending)]
                    pending = ""
                section = _section_of(text) or section
                continue
            pending = f"{pending} {text}" if pending else text
            if len(pending) >= PARA_MIN:
                out += [(section, p) for p in _split_long(pending)]
                pending = ""
    if pending:
        out += [(section, p) for p in _split_long(pending)]
    return [(s, p) for s, p in out if len(p) >= MIN_LEN]


_NUMBERED_HEADING = re.compile(  # "2 Related Work", "3.1. Results", "IV. CONCLUSION"; and unnumbered
    # "Abstract", "References" only when followed by a capital, bracket, digit or dash (a heading, not prose)
    r"(?:(?<=[\s.])|^)(?:(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVX]{1,4}\.)\s+(" + "|".join(p for _, p in SECTIONS) +
    r")|(Abstract|ABSTRACT|References|REFERENCES|Acknowledg\w*|ACKNOWLEDG\w*|Bibliography)"
    r"(?=\s*[:—–\-]|\s+[A-Z\[\d]))", re.IGNORECASE)


def _real_heading(m) -> bool:
    word = m.group(1) or m.group(2)
    return word[:1].isupper()  # headings are capitalised; "3 models" in prose is not a heading


def paragraphs_from_text(text: str) -> list[tuple[str, str]]:
    """(section, paragraph) pairs from flat text (no layout): sentence-aligned units; sections come from
    headings located by position in the text (sentence splitting would break "2. Related Work" apart)."""
    text = _HYPHEN_BREAK.sub(r"\1", " ".join(text.split()))
    marks = [(m.start(), _section_of(m.group(1) or m.group(2))) for m in _NUMBERED_HEADING.finditer(text)
             if _real_heading(m)]
    marks = [(pos, sec) for pos, sec in marks if sec]
    # a heading always starts a new paragraph: cut the text into sections first, then pack sentences
    bounds = [(0, "body")] + marks
    out = []
    for (start, section), (end, _) in zip(bounds, bounds[1:] + [(len(text), None)]):
        current = ""
        for sentence in _SENT_SPLIT.split(text[start:end].strip()):
            if current and len(current) + len(sentence) + 1 > PARA_TARGET:
                out.append((section, current))
                current = sentence
            else:
                current = f"{current} {sentence}" if current else sentence
        if current:
            out.append((section, current))
    return [(s, p) for s, p in out if len(p) >= MIN_LEN]


def tag_paragraph(text: str, section: str) -> list[str]:
    tags = [f"section:{section}"]
    tags += [f"has:{name}" for name, rx in FEATURES.items() if rx.search(text)]
    qtypes = [q for q, rx in QUESTION_CUES.items() if len(rx.findall(text)) >= (1 if q != "predictive" else 2)]
    if "has:numbers" in tags or "has:equation" in tags:
        qtypes.append("procedural")
    if "has:definition" in tags or "has:numbers" in tags or not qtypes:
        qtypes.append("factual")
    tags += [f"q:{q}" for q in dict.fromkeys(qtypes)]
    return tags
