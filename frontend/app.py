"""
Streamlit frontend entry point.
Run locally:  streamlit run frontend/app.py
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — why this sys.path fix exists
# ============================================================================
# `streamlit run frontend/app.py` makes Python treat THIS file's own folder
# (frontend/) as the "current directory" for imports — NOT the project
# root. So when a line below says `from frontend.auth_ui import ...`,
# Python looks for a package called "frontend" and can't find one,
# because it's already standing INSIDE frontend/, not above it. That's
# exactly the `ModuleNotFoundError: No module named 'frontend'` you'd hit
# without this fix.
#
# The fix: explicitly add the PARENT of this file's folder (the actual
# project root, one level up from frontend/) to `sys.path` — the list of
# folders Python searches when you write an `import` statement — before
# any `from frontend...` import runs. This must happen FIRST, before the
# imports below, or they'll still fail.
# ============================================================================
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from frontend.auth_ui import render_login, render_logout_button
from frontend.chat_ui import render_chat
from frontend.components.admin_dashboard import render_admin_dashboard
from frontend.components.cds_lookup_ui import render_cds_lookup
from frontend.components.esor_tools_ui import render_esor_tools

st.set_page_config(page_title="Order Management Co-Pilot", page_icon="📦", layout="wide")

with open("frontend/assets/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

if "access_token" not in st.session_state:
    st.session_state.access_token = None
    st.session_state.role = None
    st.session_state.user_id = None
    st.session_state.chat_history = []

if not st.session_state.access_token:
    render_login()
else:
    with st.sidebar:
        st.markdown(f"**Logged in as:** {st.session_state.user_id}")
        st.markdown(f"**Role:** {st.session_state.role}")
        render_logout_button()

    if st.session_state.role == "admin":
        tab_chat, tab_cds, tab_esor, tab_admin = st.tabs(["💬 Chat", "📋 CDS Lookup", "📦 ESOR Tools", "🛠️ Admin Dashboard"])
        with tab_chat:
            render_chat()
        with tab_cds:
            render_cds_lookup()
        with tab_esor:
            render_esor_tools()
        with tab_admin:
            render_admin_dashboard()
    else:
        tab_chat, tab_cds, tab_esor = st.tabs(["💬 Chat", "📋 CDS Lookup", "📦 ESOR Tools"])
        with tab_chat:
            render_chat()
        with tab_cds:
            render_cds_lookup()
        with tab_esor:
            render_esor_tools()
