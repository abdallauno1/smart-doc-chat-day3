
import os
import streamlit as st
import requests

API_URL = os.getenv("API_URL", "http://api:8000")
st.set_page_config(page_title="Smart Document Chat — Day 3", layout="wide")

st.title("📄 Smart Document Chat — Day 3 (Streamlit)")
st.caption("Upload docs, build a persistent vector index, and chat with your docs.")

with st.sidebar:
    st.header("Settings")
    namespace = st.text_input("Namespace (collection)", "default")
    provider = st.selectbox("Provider", ["local", "openai"], index=0)
    top_k = st.slider("Top-K", 1, 10, 4)
    st.divider()
    st.caption("API")
    st.text(API_URL)

st.subheader("Upload a document (PDF/TXT)")
uploaded = st.file_uploader("Choose a file", type=["pdf", "txt"])
if uploaded and st.button("Upload"):
    files = {"file": (uploaded.name, uploaded.getvalue())}
    data = {"namespace": namespace, "provider": provider}
    with st.spinner("Uploading and indexing..."):
        r = requests.post(f"{API_URL}/upload", files=files, data=data, timeout=120)
    if r.ok:
        st.success(f"Ingested {r.json().get('chunks_added', 0)} chunks into '{namespace}'.")
    else:
        st.error(f"Upload failed: {r.status_code} — {r.text}")

st.divider()

st.subheader("Ask your documents")
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Question")
if st.button("Ask") and question.strip():
    payload = {"question": question, "namespace": namespace, "provider": provider, "top_k": top_k}
    with st.spinner("Searching and answering..."):
        r = requests.post(f"{API_URL}/ask", json=payload, timeout=120)
    if r.ok:
        data = r.json()
        st.session_state.history.append(("user", question))
        st.session_state.history.append(("assistant", data.get("answer", "")))
        sources = data.get("sources", [])
        if sources:
            st.write("**Sources:**")
            for s in sources:
                st.code(s, language="markdown")
    else:
        st.error(f"Ask failed: {r.status_code} — {r.text}")

if st.session_state.history:
    st.divider()
    st.subheader("Chat History")
    for role, text in st.session_state.history:
        if role == "user":
            st.markdown(f"**You:** {text}")
        else:
            st.markdown(f"**Assistant:** {text}")
