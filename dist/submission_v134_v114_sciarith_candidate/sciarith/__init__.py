"""sciarith: make LLM answers to science calculations right.

    >>> import sciarith
    >>> text, fixes = sciarith.check("V = 15,207 m² × 40.5 m = 615,283.5 m³")
    >>> text
    'V = 15,207 m² × 40.5 m = 615,883.5 m³'

Modules: ``checker`` (answer arithmetic and unit-conversion check, no dependencies), ``prompts`` (calculation-question
detection and instructions), ``pdf_text`` (PDF text that keeps exponents; needs PyMuPDF), ``bench`` (benchmark any
Ollama / OpenAI-compatible model on SciBench or your own questions).
"""
from .checker import check, fix
from .prompts import CALC_INSTRUCTIONS, is_calculation, system_prompt

__all__ = ['check', 'fix', 'is_calculation', 'system_prompt', 'CALC_INSTRUCTIONS']
__version__ = '0.1.0'
