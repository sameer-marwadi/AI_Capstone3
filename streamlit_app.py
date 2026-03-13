"""
Minimal Streamlit demo: Chat UI mockup for dialogue summarization.

- Lets you paste a dialogue (or build a quick "chat" message-by-message)
- Generates a summary using a local Hugging Face model
- Defaults to a free summarization model (BART CNN) for strong out-of-the-box quality.

Run:
  pip install -r requirements.txt
  streamlit run streamlit_app.py
"""

import time
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(page_title="Acme Chat Summarizer (POC)", layout="wide")

@st.cache_resource
def load_model(model_name: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    mdl.to(device)
    return tok, mdl, device

def generate_summary(tokenizer, model, device, dialogue: str, max_input_len: int, max_new_tokens: int, num_beams: int):
    dialogue = " ".join(dialogue.strip().split())
    enc = tokenizer(
        dialogue,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_len,
    ).to(device)

    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(gen[0], skip_special_tokens=True).strip()

# ---------------- UI ----------------

st.title("Acme Communications — Dialogue Summarization POC")
st.caption("Minimal chat UI mockup that summarizes a group chat conversation.")

with st.sidebar:
    st.header("Model")
    model_name = st.selectbox(
        "Choose a free HF model",
        [
            "facebook/bart-large-cnn",
            "google/flan-t5-base",
            "t5-small",
        ],
        index=0,
        help="These models are downloaded from Hugging Face on first run.",
    )
    st.divider()
    st.header("Generation settings")
    max_input_len = st.slider("Max input tokens", 128, 1024, 512, step=64)
    max_new_tokens = st.slider("Max new tokens", 32, 256, 96, step=16)
    num_beams = st.slider("Beam search beams", 1, 8, 4, step=1)
    st.divider()
    st.header("Tips")
    st.write("- Paste a full SAMSum-style dialogue, or build one message-by-message.")
    st.write("- For production: add safety filters + caching + async jobs.")

tokenizer, model, device = load_model(model_name)

col1, col2 = st.columns([1, 1], gap="large")

# --- Left: chat builder ---
with col1:
    st.subheader("Chat thread (mock)")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render messages
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # Input to add a message
    role = st.selectbox("Role", ["user", "assistant"], index=0, key="role_select")
    msg = st.chat_input("Type a message and press Enter")
    if msg:
        st.session_state.messages.append({"role": role, "content": msg})
        st.rerun()

    st.write("")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# --- Right: summarization ---
with col2:
    st.subheader("Summary")
    st.write("Generate a concise recap of the conversation.")

    # Build a SAMSum-like dialogue string from messages
    dialogue_lines = []
    for i, m in enumerate(st.session_state.messages, start=1):
        speaker = "A" if m["role"] == "user" else "B"
        dialogue_lines.append(f"{speaker}: {m['content']}")
    dialogue_text = "\n".join(dialogue_lines)

    st.text_area("Dialogue text used for summarization", value=dialogue_text, height=280)

    if st.button("Summarize conversation", type="primary", disabled=(len(dialogue_text.strip()) == 0)):
        with st.spinner("Generating summary..."):
            t0 = time.time()
            summary = generate_summary(
                tokenizer=tokenizer,
                model=model,
                device=device,
                dialogue=dialogue_text,
                max_input_len=max_input_len,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
            dt = time.time() - t0

        st.success(f"Done in {dt:.2f}s on {device}.")
        st.markdown("### Generated summary")
        st.write(summary)

st.divider()
st.caption("POC demo. Next steps: add speaker names, detect decisions/action items, and store summaries per thread.")
