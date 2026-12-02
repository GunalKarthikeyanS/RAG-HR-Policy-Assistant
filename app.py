"""Streamlit interface. It talks to the API, so start the API first:

    uvicorn api:app --port 8000
    streamlit run app.py
"""
import os

import requests
import streamlit as st

API = os.getenv("HR_RAG_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="Handbook Assistant", page_icon="📘", layout="wide")


def api(method: str, path: str, **kwargs) -> dict:
    try:
        r = requests.request(method, f"{API}{path}", timeout=600, **kwargs)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API}. Start it first with:  uvicorn api:app --port 8000")
        st.stop()
    if r.status_code >= 400:
        st.error(r.json().get("detail", r.text))
        st.stop()
    return r.json()


health = api("GET", "/health")

with st.sidebar:
    st.header("Handbook")
    st.caption(f"Loaded: {health['handbook'] or 'none'} ({health['passages']} passages)")
    upload = st.file_uploader("Use a different handbook (PDF)", type="pdf")
    if upload and st.session_state.get("uploaded") != upload.name:
        with st.spinner("Reading the handbook and building the search index..."):
            api("POST", "/handbook", files={"file": (upload.name, upload.getvalue(), "application/pdf")})
        st.session_state.uploaded = upload.name
        st.session_state.history = []
        st.rerun()
    url = st.text_input("...or a policy web page", placeholder="https://company.com/hr/policies")
    follow = st.checkbox("Also read the pages and PDFs it links to", value=True,
                         help="For a list of policies: reads every linked policy on the same site.")
    if st.button("Load page", disabled=not url):
        with st.spinner("Reading the pages and building the search index (a site with many "
                        "pages can take a few minutes)..."):
            api("POST", "/handbook/url", json={"url": url.strip(), "follow_links": follow})
        st.session_state.uploaded = url
        st.session_state.history = []
        st.rerun()

    st.header("Settings")
    model = st.selectbox("Answer model", ["llama3.2", "llama3"],
                         help="llama3.2 (3B) is about 2x faster on CPU and was as accurate in evaluation.")
    check = st.toggle("Check every sentence against its source", value=True)

    st.header("Company reminders")
    reminders = st.text_area(
        "Shown below answers, clearly marked as HR notes (never mixed into the handbook answer)",
        placeholder="e.g. Questions about leave? Email hr@company.com",
    )

st.title("📘 Employee Handbook Assistant")
st.caption("Answers come only from the handbook, with the section and page they came from.")

if not health["passages"]:
    st.info("Upload a handbook PDF in the sidebar to start.")
    st.stop()

st.session_state.setdefault("history", [])


def show(result: dict) -> None:
    st.markdown(result["answer"])
    if result["sources"]:
        with st.expander(f"Sources ({len(result['sources'])})"):
            for s in result["sources"]:
                where = (f"[open page]({s['source']})" if s.get("source", "").startswith("http")
                         else f"page {s['page']}")
                st.markdown(f"**[{s['n']}] {s['section']}**, {where}")
                st.caption(s["text"])
    v = result["verification"]
    if v:
        unsupported = [s for s in v["sentences"] if not s["supported"]]
        if unsupported:
            st.warning(f"{len(unsupported)} sentence(s) could not be confirmed in the cited text. "
                       "Check the sources before relying on them.")
            for s in unsupported:
                st.caption(f"• {s['sentence']}")
        else:
            st.caption(f"✓ Every sentence is supported by its cited source ({v['faithfulness']:.0%}).")
    if reminders.strip():
        st.info(f"**HR reminder** (not from the handbook): {reminders.strip()}")
    st.caption("⏱ " + " · ".join(f"{k.removesuffix('_s')} {t:.1f}s" for k, t in result["timings"].items()))


for item in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant"):
        show(item)

if question := st.chat_input("Ask about a policy, e.g. How do I apply to work from home?"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook..."):
            result = api("POST", "/ask", json={"question": question, "model": model, "check": check})
        show(result)
    st.session_state.history.append(result)