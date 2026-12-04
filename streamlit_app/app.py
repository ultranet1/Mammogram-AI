"""Frozen Streamlit demo: the research app now lives in the Django + React stack.

This page stays so the public Streamlit link keeps working. Set MAMMO_APP_URL (an environment
variable or a Streamlit secret) to the new app's address to show a link to it.
"""

import os

import streamlit as st

st.set_page_config(page_title="Mammogram AI (Breast Cancer Diagnosis)", page_icon="🩻", layout="centered")

url = os.environ.get("MAMMO_APP_URL")
try:
    url = url or st.secrets.get("MAMMO_APP_URL")
except Exception:  # no secrets file configured
    pass

st.title("Mammogram AI (Breast Cancer Diagnosis) has moved")
st.write(
    "The Mammogram AI research prototype runs as a web app with a React frontend, a Django backend and a "
    "separate model service. This page no longer runs the model."
)
if url:
    st.link_button("Open the new app", url)
else:
    st.info("Run it yourself from the repository with `make up`, then open http://localhost:8080.")
st.caption("Research demonstration only. Not for clinical diagnosis, screening, triage or treatment.")
