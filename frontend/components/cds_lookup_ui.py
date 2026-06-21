"""
CDS dropdown lookup panel: sheet -> customer(s) -> field(s), all selected
from menus, no typing required. Calls /api/v1/cds/* directly — this never
touches the chat/RAG pipeline.
"""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def _headers():
    return {"Authorization": f"Bearer {st.session_state.access_token}"}


def render_cds_lookup() -> None:
    st.subheader("📋 Customer Data Sheet Lookup")
    st.caption("Select a sheet, customer(s), and field(s) — no typing needed.")

    try:
        sheets_resp = requests.get(f"{API_URL}/api/v1/cds/sheets", headers=_headers(), timeout=10)
    except requests.RequestException as exc:
        st.error(f"API unreachable: {exc}")
        return

    if sheets_resp.status_code == 503:
        st.warning("CDS workbook isn't configured yet. Set document_ingestion.cds_file_path in settings.yaml.")
        return
    if sheets_resp.status_code != 200:
        st.error(f"Could not load CDS sheets: {sheets_resp.text}")
        return

    data = sheets_resp.json()
    sheets, unavailable = data["sheets"], data["unavailable"]
    if unavailable:
        st.caption(f"⚠️ Unavailable sheets (image-only or empty): {', '.join(unavailable)}")

    sheet = st.selectbox("Sheet (business segment)", sheets)
    if not sheet:
        return

    customers_resp = requests.get(f"{API_URL}/api/v1/cds/customers", params={"sheet": sheet}, headers=_headers(), timeout=10)
    attrs_resp = requests.get(f"{API_URL}/api/v1/cds/attributes", params={"sheet": sheet}, headers=_headers(), timeout=10)
    customers = customers_resp.json().get("customers", []) if customers_resp.status_code == 200 else []
    attributes = attrs_resp.json().get("attributes", []) if attrs_resp.status_code == 200 else []

    selected_customers = st.multiselect("Customer(s)", customers)
    selected_attributes = st.multiselect("Field(s)", attributes)

    if st.button("Look up") and selected_customers and selected_attributes:
        resp = requests.post(
            f"{API_URL}/api/v1/cds/lookup",
            json={"sheet": sheet, "customers": selected_customers, "attributes": selected_attributes},
            headers=_headers(),
            timeout=10,
        )
        if resp.status_code == 200:
            st.dataframe(resp.json()["table"])
        else:
            st.error(f"Lookup failed: {resp.text}")
