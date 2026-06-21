"""
Admin dashboard:
- Indexing status
- Manual reindex
- Document upload
- Uploaded file browser
- Live metrics
"""
from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
UPLOAD_DIR = Path("./data/uploads")


def _headers():
    return {
        "Authorization": f"Bearer {st.session_state.access_token}"
    }


def render_admin_dashboard() -> None:
    st.subheader("🛠️ System Monitoring")

    # ==========================================================
    # DOCUMENT INDEXING
    # ==========================================================
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📚 Document Indexing")

        try:
            status_resp = requests.get(
                f"{API_URL}/api/v1/documents/status",
                headers=_headers(),
                timeout=10,
            )

            if status_resp.status_code == 200:
                status = status_resp.json()

                st.metric(
                    "Total Documents",
                    status.get("total_documents", 0),
                )

                st.metric(
                    "Indexed",
                    status.get("indexed_documents", 0),
                )

                st.metric(
                    "Failed",
                    status.get("failed_documents", 0),
                )

                if status.get("in_progress"):
                    st.info("Indexing currently running...")
            else:
                st.warning("Could not fetch indexing status.")

        except requests.RequestException as exc:
            st.error(f"API unreachable: {exc}")

        st.markdown("---")

        if st.button(
            "🔄 Trigger Full Reindex",
            use_container_width=True,
        ):
            try:
                with st.spinner("Reindexing documents..."):

                    resp = requests.post(
                        f"{API_URL}/api/v1/admin/reindex",
                        json={},
                        headers=_headers(),
                        timeout=600,
                    )

                if resp.status_code == 200:
                    st.success("Reindex completed successfully.")
                    st.json(resp.json())
                else:
                    st.error(f"Reindex failed:\n{resp.text}")

            except requests.RequestException as exc:
                st.error(f"API unreachable: {exc}")

    # ==========================================================
    # METRICS
    # ==========================================================
    with col2:
        st.markdown("### 📈 Performance Metrics")

        try:
            metrics_resp = requests.get(
                f"{API_URL}/api/v1/metrics",
                headers=_headers(),
                timeout=10,
            )

            if metrics_resp.status_code == 200:
                metrics = metrics_resp.json()

                st.metric(
                    "Cache Hit Rate",
                    f"{(metrics.get('cache_hit_rate') or 0) * 100:.1f}%"
                )

                latency = metrics.get("latency_ms", {})

                st.metric(
                    "P50 Latency (ms)",
                    latency.get("p50", "—"),
                )

                st.metric(
                    "P95 Latency (ms)",
                    latency.get("p95", "—"),
                )

                st.metric(
                    "P99 Latency (ms)",
                    latency.get("p99", "—"),
                )

                ragas_scores = metrics.get("avg_ragas_scores")

                if ragas_scores:
                    st.markdown("#### Average RAGAS Scores")
                    st.json(ragas_scores)

            else:
                st.warning("Could not fetch metrics.")

        except requests.RequestException as exc:
            st.error(f"API unreachable: {exc}")

    # ==========================================================
    # DOCUMENT UPLOAD
    # ==========================================================
    st.markdown("---")
    st.markdown("## 📤 Upload Documents")

    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX, or XLSX",
        type=["pdf", "docx", "xlsx"],
        help="Document will be automatically indexed after upload.",
    )

    if uploaded_file is not None:

        if st.button(
            "⬆️ Upload & Index",
            use_container_width=True,
        ):
            try:
                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type,
                    )
                }

                with st.spinner(
                    "Uploading and indexing document..."
                ):
                    response = requests.post(
                        f"{API_URL}/api/v1/documents/upload",
                        files=files,
                        headers=_headers(),
                        timeout=600,
                    )

                if response.status_code == 200:
                    st.success(
                        f"Successfully uploaded and indexed: "
                        f"{uploaded_file.name}"
                    )

                    st.json(response.json())

                else:
                    st.error(
                        f"Upload failed:\n{response.text}"
                    )

            except requests.RequestException as exc:
                st.error(f"API unreachable: {exc}")

    # ==========================================================
    # LOCAL FILE VIEW
    # ==========================================================
    st.markdown("---")
    st.markdown("## 📂 Uploaded Files")

    if UPLOAD_DIR.exists():

        files = sorted(
            [
                f
                for f in UPLOAD_DIR.iterdir()
                if f.is_file()
            ],
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )

        if not files:
            st.info("No files found.")

        else:
            for file in files:

                size_mb = round(
                    file.stat().st_size / (1024 * 1024),
                    2,
                )

                st.write(
                    f"📄 **{file.name}** "
                    f"({size_mb} MB)"
                )

    else:
        st.info(
            "Upload directory does not exist yet."
        )