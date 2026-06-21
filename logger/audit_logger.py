"""
Audit trail for every query and data access event, required for the
'Zero security breaches or data privacy incidents' success metric.
Writes structured records; swap `_persist` for a DB/append-only store
in production.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# "Audit logging" means recording WHO did WHAT and WHEN, permanently and
# separately from your normal application logs (logger/log_manager.py).
# This matters for two different reasons: SECURITY (if data ever leaks,
# you need to be able to answer "who accessed what, and when?") and
# COMPLIANCE (proving you have a complete trail of data access is often
# a literal regulatory/contractual requirement for enterprise systems
# handling customer data, which is exactly this project's situation).
#
# Notice this writes to its own file (`data/audit_log.jsonl` — "JSON
# Lines": one JSON object per line, easy to append to and easy to stream
# into a log aggregator later) rather than mixing audit records into
# general app logs. Audit records need to be tamper-evident and
# long-retained; ordinary debug logs don't.
#
# 🚀 PRODUCTION UPGRADE PATH
#   A flat `.jsonl` file is fine for a scaffold but isn't durable or
#   queryable enough for production: move this to either (a) a proper
#   database table with restricted write/no-delete permissions, or (b) a
#   dedicated log pipeline (e.g. ship to Elasticsearch/Splunk/CloudWatch)
#   where it can't be edited after the fact and is easy to search across
#   millions of records.
# ============================================================================


import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from logger.log_manager import log_info

AUDIT_LOG_PATH = Path("./data/audit_log.jsonl")


def _persist(record: Dict[str, Any]) -> None:
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def record_query(
    user_id: str,
    query: str,
    answer_preview: str,
    sources: Optional[list] = None,
    role: Optional[str] = None,
) -> None:
    record = {
        "event": "query",
        "user_id": user_id,
        "role": role,
        "query": query,
        "answer_preview": answer_preview[:200],
        "sources": sources or [],
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    _persist(record)
    log_info("audit:query", user_id=user_id, role=role)


def record_data_access(user_id: str, resource: str, action: str) -> None:
    record = {
        "event": "data_access",
        "user_id": user_id,
        "resource": resource,
        "action": action,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    _persist(record)
    log_info("audit:data_access", user_id=user_id, resource=resource, action=action)


def record_security_event(user_id: str, event_type: str, details: str) -> None:
    record = {
        "event": "security",
        "user_id": user_id,
        "event_type": event_type,
        "details": details,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    _persist(record)
    log_info("audit:security", user_id=user_id, event_type=event_type)
