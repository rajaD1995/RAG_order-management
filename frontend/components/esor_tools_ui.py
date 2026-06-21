"""
ESOR panel: two tools, both deterministic table operations (no chat, no
LLM): order-status batch lookup, and source-order matching where the
input criteria are entered as an editable table — column set is whatever
the user types into the header row, matching the 'fields may vary'
requirement directly in the UI.
"""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def _headers():
    return {"Authorization": f"Bearer {st.session_state.access_token}"}


def render_esor_tools() -> None:
    st.subheader("📦 ESOR Order Tools")

    tab_status, tab_match = st.tabs(["Order Status Lookup", "Source-Order Matching"])

    with tab_status:
        st.caption("Paste a list of order numbers (comma or newline separated).")
        raw = st.text_area("Order numbers", placeholder="2006587891, 2006587892")
        if st.button("Check status") and raw.strip():
            order_numbers = [v.strip() for v in raw.replace("\n", ",").split(",") if v.strip()]
            resp = requests.post(
                f"{API_URL}/api/v1/esor/order-status",
                json={"order_numbers": order_numbers},
                headers=_headers(),
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                st.dataframe(pd.DataFrame(data["results"]))
                if data["missing_order_numbers"]:
                    st.warning(f"Not found: {', '.join(data['missing_order_numbers'])}")
            else:
                st.error(f"Lookup failed: {resp.text}")

    with tab_match:
        st.caption(
            "Enter one row per new order. Use whichever columns you have data "
            "for — blank cells are simply skipped as filters for that row."
        )
        default_df = pd.DataFrame(
            [{"specification": "", "coil id": "", "surface finish": "", "gauge": "", "width": ""}]
        )
        edited_df = st.data_editor(default_df, num_rows="dynamic", use_container_width=True)

        if st.button("Find source orders"):
            rows = edited_df.replace("", None).dropna(how="all").to_dict(orient="records")
            resp = requests.post(
                f"{API_URL}/api/v1/esor/source-order-match/batch",
                json={"criteria_rows": rows},
                headers=_headers(),
                timeout=20,
            )
            if resp.status_code == 200:
                results_df = pd.DataFrame(resp.json()["results"])

                def _highlight(row):
                    color = "background-color: #c6efce" if row.get("match_type") == "repeat_part" else ""
                    return [color] * len(row)

                st.dataframe(results_df.style.apply(_highlight, axis=1))
                st.caption("🟩 green = repeat part (gauge & width match the source order) · no color = new part")
            else:
                st.error(f"Matching failed: {resp.text}")
