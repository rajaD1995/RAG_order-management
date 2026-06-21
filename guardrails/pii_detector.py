"""
Wraps Microsoft Presidio for PII detection/masking. Falls back to a small
set of regex patterns if Presidio's NLP models aren't installed, so the
guardrail pipeline never silently no-ops in a constrained environment.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — data protection in practice
# ============================================================================
# "Microsoft Presidio" is an open-source library specifically built to
# find and redact PII (names, emails, phone numbers, SSNs, credit cards,
# ...) in free text using NLP models, not just regex. It's more accurate
# than hand-written regex (it understands context — "John" near "Mr." is
# probably a name; "John" the river is not), but it needs extra ML models
# downloaded, which might not be available in every environment.
#
# New OOP concept here: the GRACEFUL DEGRADATION pattern. `_try_load_presidio()`
# attempts to load the real library; if that fails (ImportError — the
# package or its models aren't installed), `_use_presidio` becomes False
# and every method below silently switches to the regex-based fallback
# instead of crashing the whole application. This is a common production
# pattern: "use the best tool available, but never let a missing
# optional dependency take down the whole system."
#
# 💼 INTERVIEW ANGLE — "How do you protect sensitive data in an LLM pipeline?"
#   PII masking BEFORE logging/caching/sending to an LLM provider (this
#   file, called from guardrails/input_guardrail.py) is one piece. The
#   FULL data-protection story for this project (per the spec) also
#   includes: encryption at rest (AES-256) and in transit (TLS 1.3),
#   role-based access control (api/dependencies.py), a complete audit
#   trail of all data access (logger/audit_logger.py), and a data
#   retention policy (auto-delete stale documents after N days). Be
#   upfront in an interview that THIS SCAFFOLD implements PII masking,
#   RBAC, and audit logging in code, but encryption-at-rest/in-transit and
#   automated retention are INFRASTRUCTURE concerns (TLS termination at
#   your load balancer, disk/volume encryption at the cloud-provider
#   level, a scheduled cleanup job) rather than application code — know
#   the distinction between "this is a line of Python" vs "this is a
#   deployment/infra configuration."
# ============================================================================


import re
from typing import List, Tuple

from logger.log_manager import log_info, log_warning

_FALLBACK_PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "PHONE": re.compile(r"\b(?:\+?\d{1,2}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
}


class PIIDetector:
    def __init__(self):
        self._analyzer = None
        self._anonymizer = None
        self._use_presidio = self._try_load_presidio()

    def _try_load_presidio(self) -> bool:
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine

            self._analyzer = AnalyzerEngine()
            self._anonymizer = AnonymizerEngine()
            return True
        except Exception as exc:  # noqa: BLE001
            log_warning("presidio_unavailable_using_regex_fallback", error=str(exc))
            return False

    def detect(self, text: str) -> List[Tuple[str, str]]:
        """Return list of (entity_type, matched_text)."""
        if self._use_presidio:
            results = self._analyzer.analyze(text=text, language="en")
            return [(r.entity_type, text[r.start : r.end]) for r in results]

        found = []
        for entity_type, pattern in _FALLBACK_PATTERNS.items():
            for match in pattern.finditer(text):
                found.append((entity_type, match.group()))
        return found

    def mask(self, text: str) -> str:
        entities = self.detect(text)
        if not entities:
            return text

        if self._use_presidio:
            results = self._analyzer.analyze(text=text, language="en")
            anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results)
            masked = anonymized.text
        else:
            masked = text
            for entity_type, value in entities:
                masked = masked.replace(value, f"[{entity_type}_REDACTED]")

        log_info("pii_masked", num_entities=len(entities))
        return masked
