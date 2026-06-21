"""Login screen and logout control for the Streamlit frontend."""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def render_login() -> None:
    st.title("📦 Order Management Co-Pilot")
    st.caption("Sign in with your OMT credentials to continue.")

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        try:
            resp = requests.post(f"{API_URL}/api/v1/auth/login", json={"username": username, "password": password}, timeout=10)
        except requests.RequestException as exc:
            st.error(f"Could not reach the API at {API_URL}: {exc}")
            return

        if resp.status_code == 200:
            data = resp.json()
            st.session_state.access_token = data["access_token"]
            st.session_state.role = data["role"]
            st.session_state.user_id = username
            st.rerun()
        else:
            st.error("Invalid username or password.")


def render_logout_button() -> None:
    if st.button("Log out"):
        st.session_state.access_token = None
        st.session_state.role = None
        st.session_state.user_id = None
        st.session_state.chat_history = []
        st.rerun()
