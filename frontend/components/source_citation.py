"""Renders the source document list under an assistant message."""
from __future__ import annotations

from typing import Dict, List

import streamlit as st


def render_sources(sources: List[Dict[str, str]]) -> None:
    if not sources:
        return
    with st.expander(f"📄 Sources ({len(sources)})"):
        for src in sources:
            doc = src.get("document", "unknown")
            path = src.get("path", "")
            st.markdown(f"- **{doc}**" + (f"  \n  `{path}`" if path else ""))
