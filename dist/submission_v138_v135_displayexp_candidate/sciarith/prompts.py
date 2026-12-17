"""Calculation-question detection and the instructions that made a 7B model calculate better.

``is_calculation(question)`` decides whether a question needs a value to be worked out, not just looked up. A plain
look-up of a stated value ("what is the beam energy?") is not a calculation, so it keeps your normal prompt.
``CALC_INSTRUCTIONS`` is the text to add to the system prompt for calculation questions only.

Why these rules (from reading a 7B model's failures on physics questions with the values in the context):
  * answer-first prompts make the model commit to a number before computing it -> work first, result last;
  * prefix slips ("125 mA = 1.25 × 10⁻⁴ A") -> convert everything to SI base units first;
  * a value the context gives for other conditions gets copied ("0.13 m³/s at 20 m/s" reused for 15 m/s) -> recompute;
  * standard relations get missed (particles per second = I/e, P = I·V) -> a short sheet of them;
  * "expression = result" steps let :func:`sciarith.check` verify every step.
"""
import re

_EXPLICIT = re.compile(
    r"\bwhat (?:will|would|should) be (?:the )?(?:[\w\-]+ ){0,3}?(?:volumen?|area|mass|ratio|rate|constant|time|energy|"
    r"power|number|total|fraction|dose|activity|flux|density|length|size)\b|\b(?:calculate|compute)\b|"
    r"\bif we (?:round|assume|take|use)\b|\bhow (?:much|many|long)\b.*\b(?:would|will|if)\b", re.I)
_QUANTITY = re.compile(
    r"\b(?:what|how)\b.{0,80}\b(?:power|energy|flux|fluence|rate|flow|mass|volume|area|fraction|percentage|time|days|"
    r"seconds|temperature|pressure|acceleration|velocity|speed|density|activity|dose|current|number|decays|neutrons|"
    r"deuterons|atoms|strength|constant|inventory|length|distance|ratio|factor)\b|\bhow (?:fast|long|many|much|far)\b",
    re.I)
# "give" is deliberately not a cue: "what cross section does FENDL give at 3 MeV?" is a look-up
_CUE = re.compile(
    r"\b(?:if|assum\w*|suppos\w*|starting from|integra\w*|differentiat\w*|derivative|estimate|in total|right after|"
    r"after \d|during the|at the (?:maximum|minimum|average|nominal)|with the same|using (?:the|q|a)|"
    r"(?:does|do|would|will) .{0,40}\b(?:deliver|produce|imply|correspond|take|reach|remain|decay|experience|heat|"
    r"pass)\w*|corresponds? to|implies?|how fast|in units of|per second|at what rate|d[A-Za-z]/dt|"
    r"decays? in (?:one|a|\d+) \w+|in (?:s|m|K|Bq|Gy|Sv)\^-?\d)\b", re.I)
_LEAD = re.compile(r"^\s*(?:in|according to|considering|given)\b[^?]{0,250}?[,.]\s+(?=\S)", re.I)


def is_calculation(question: str) -> bool:
    """True when the question asks for a value that has to be worked out from given values."""
    q = _LEAD.sub('', ' '.join(question.split()), count=1)  # "In the paper X, what ..." -> "what ..."
    return bool(_EXPLICIT.search(q) or (_QUANTITY.search(q) and _CUE.search(q)))


CALC_INSTRUCTIONS = (
    'For calculations, first convert every value to SI base units (mA = 10^-3 A, mm = 10^-3 m, '
    'MeV = 10^6 eV = 1.602 × 10^-13 J). If the context gives a value for other conditions than the question (another '
    'velocity, number of beams or time), recompute it for the asked conditions instead of copying it. Write the '
    'equation, substitute the values with their units (scientific notation such as 2.5 × 10^-3 for very large or small '
    'numbers), write each step as expression = result, and end with one sentence giving the final value with its unit; '
    'the result may come last. Standard relations: particles per second = I/e (e = 1.602 × 10^-19 C); beam power '
    'P = I × V (1 mA at 1 MeV = 1 kW); λ = ln2/T½; activity A = λN; build-up from zero A(t) = A_eq(1 − e^(−λt)); '
    'decay A = A0·e^(−λt), dA/dt = −λA; centripetal a = v²/r; flow Q = cross-section × v; mass flow ṁ = ρQ; '
    'heat P = ṁ·c_p·ΔT; fluence = flux × time.')


def system_prompt(question: str, base: str) -> str:
    """``base`` plus the calculation instructions when the question is a calculation."""
    return f'{base.rstrip()} {CALC_INSTRUCTIONS}' if is_calculation(question) else base
