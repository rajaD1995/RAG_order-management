"""
Calculator tool: safely evaluates arithmetic expressions extracted from a
sub-question (e.g. pack-code rules like '24 if MDW then 24 else 16.5', or
simple order-quantity math). Uses `asteval` rather than `eval()` to avoid
arbitrary code execution.
"""
from __future__ import annotations

import re
from typing import Any, Dict

from asteval import Interpreter

from logger.log_manager import log_info

_EXPRESSION_PATTERN = re.compile(r"[-+/*().\d\s]{3,}")


async def run(question: str) -> Dict[str, Any]:
    """Extract and evaluate the first arithmetic expression found in the
    question. Returns {'expression': str, 'value': float} or an error."""
    match = _EXPRESSION_PATTERN.search(question)
    if not match:
        return {"error": "No arithmetic expression found in the question."}

    expression = match.group().strip()
    interpreter = Interpreter()
    value = interpreter(expression)

    if interpreter.error:
        log_info("calculator_tool_error", expression=expression)
        return {"error": f"Could not evaluate expression: {expression}"}

    return {"expression": expression, "value": value}
