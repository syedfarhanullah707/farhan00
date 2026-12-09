# Notebook – a NotebookLM-style app (Streamlit + Groq)

Add sources (PDF, DOCX, TXT/MD, web page, YouTube, pasted text) and get: chat with citations,
audio overview (2-host podcast), video overview (narrated slides, MP4), study guide, briefing doc,
FAQ, quiz, flashcards, mind map, timeline.

## Run locally
    pip install -r requirements.txt
    cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # put your Groq key inside
    streamlit run app.py

## Deploy
1. Push this folder to a GitHub repo (`secrets.toml` is git-ignored – never commit your key).
2. share.streamlit.io → New app → pick repo, branch, main file `app.py`.
3. Advanced settings → Secrets → `GROQ_API_KEY = "gsk_..."`.

## Tests
    pip install pytest && pytest tests
