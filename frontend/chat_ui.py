"""Main chat interface: markdown-rendered conversation, source citations,
and per-user query history."""
from __future__ import annotations

import os

import requests
import streamlit as st

from frontend.components.source_citation import render_sources

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def render_chat() -> None:
    st.subheader("Ask about customer specs, order entry rules, or order status")

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("sources"):
                render_sources(turn["sources"])

    if prompt := st.chat_input("e.g. What is Nextech's coil ID?"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and Oracle EBS..."):
                answer, sources, warnings, latency_ms = _ask(prompt)
            st.markdown(answer)
            if sources:
                render_sources(sources)
            for w in warnings:
                st.warning(w)
            st.caption(f"Response time: {latency_ms:.0f} ms")

        st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": sources})


def _ask(query: str):
    headers = {"Authorization": f"Bearer {st.session_state.access_token}"}
    try:
        resp = requests.post(
            f"{API_URL}/api/v1/chat/query",
            json={"query": query},
            headers=headers,
            timeout=30,
        )
    except requests.RequestException as exc:
        return f"⚠️ Could not reach the API: {exc}", [], [], 0.0

    if resp.status_code != 200:
        return f"⚠️ Error {resp.status_code}: {resp.text}", [], [], 0.0

    data = resp.json()
    return data["answer"], data.get("sources", []), data.get("warnings", []), data.get("latency_ms", 0.0)
