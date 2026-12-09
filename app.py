import os

import streamlit as st

import generators as g
import media
import rag
import sources as src
from llm import LLM, LLMError, MODELS

st.set_page_config(page_title="Notebook", page_icon="📓", layout="wide")

st.markdown("""
<style>
h1, h2, h3 { letter-spacing: -0.01em; }
.block-container { padding-top: 2rem; max-width: 1100px; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; flex-wrap: wrap; }
.src-chip { display:inline-block; padding:2px 8px; border-radius:6px; background:#e3ebe5;
            font-size:.75rem; margin-right:6px; }
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("sources", [])
ss.setdefault("chunks", [])
ss.setdefault("bm25", None)
ss.setdefault("out", {})
ss.setdefault("chat", [])
ss.setdefault("fc_i", 0)
ss.setdefault("fc_flip", False)
ss.setdefault("quiz_checked", False)


def reindex():
    ss.chunks = rag.chunk_sources(ss.sources)
    ss.bm25 = rag.BM25(ss.chunks) if ss.chunks else None
    ss.out = {}  # outputs belong to the old source set
    ss.quiz_checked = False
    ss.fc_i, ss.fc_flip = 0, False


def add_source(fn, *a):
    try:
        s = fn(*a)
    except Exception as e:
        st.sidebar.error(str(e))
        return False
    if any(x.name == s.name and x.text == s.text for x in ss.sources):
        st.sidebar.info("That source is already in the notebook.")
        return False
    ss.sources.append(s)
    reindex()
    return True


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📓 Notebook")
    default_key = ""
    try:
        default_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass
    default_key = default_key or os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input("Groq API key", value=default_key, type="password",
                            help="Free key at console.groq.com")
    model_label = st.selectbox("Model", list(MODELS))
    ctx_chars = st.slider("Context size (characters)", 6000, 40000, 18000, 2000,
                          help="How much source text goes into each generation. Lower it if you "
                               "hit Groq rate limits.")

    st.divider()
    st.subheader("Sources")
    files = st.file_uploader("PDF, DOCX, TXT, MD", type=["pdf", "docx", "txt", "md"],
                             accept_multiple_files=True, key="uploader")
    if files and st.button("Add uploaded files", width="stretch"):
        for f in files:
            add_source(src.from_upload, f)
        st.rerun()

    url = st.text_input("Web page or YouTube link", placeholder="https://…")
    if st.button("Add link", width="stretch") and url.strip():
        with st.spinner("Fetching…"):
            fn = src.from_youtube if src.youtube_id(url) else src.from_url
            ok = add_source(fn, url.strip())
        if ok:
            st.rerun()

    with st.expander("Paste text"):
        pasted = st.text_area("Text", height=120, label_visibility="collapsed")
        if st.button("Add pasted text", width="stretch") and pasted.strip():
            add_source(src.from_paste, pasted)
            st.rerun()

    for i, s in enumerate(ss.sources):
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"<span class='src-chip'>{s.kind}</span>{s.name} "
                    f"<small>({len(s.text):,} chars)</small>", unsafe_allow_html=True)
        if c2.button("✕", key=f"rm{i}", help="Remove"):
            ss.sources.pop(i)
            reindex()
            st.rerun()


def get_llm():
    return LLM(api_key, MODELS[model_label])


# ------------------------------------------------------------------ main
st.title("Your notebook")
if not ss.sources:
    st.info("Add a source in the sidebar — a PDF, Word file, web page, YouTube link or "
            "pasted text — and every tool below will work from it.")
    st.stop()

st.caption(f"{len(ss.sources)} source(s) · {len(ss.chunks)} passages · "
           f"{sum(len(s.text) for s in ss.sources):,} characters")

focus = st.text_input("Optional focus for generated outputs",
                      placeholder="e.g. 'for a beginner', 'only chapter 2', 'in a formal tone'")


def ctx():
    return rag.overview_context(ss.chunks, ctx_chars)


def generate(key, label, fn):
    """Run a generator once, store the result, show errors nicely."""
    if st.button(f"Generate {label}", key=f"gen_{key}", type="primary"):
        try:
            with st.spinner(f"Writing {label.lower()}…"):
                ss.out[key] = fn()
        except (LLMError, media.MediaError) as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {e}")
    return ss.out.get(key)


tabs = st.tabs(["💬 Chat", "🎧 Audio", "🎬 Video", "📘 Study guide", "📄 Briefing",
                "❓ FAQ", "📝 Quiz", "🗂 Flashcards", "🧠 Mind map", "🕰 Timeline"])

# ---- chat
with tabs[0]:
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Ask anything about your sources")
    if q:
        ss.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            try:
                hits = ss.bm25.search(q, k=6) or ss.chunks[:4]
                ans = g.chat_answer(get_llm(), q, rag.format_chunks(hits), ss.chat[:-1])
            except LLMError as e:
                ans = f"⚠️ {e}"
            st.markdown(ans)
        ss.chat.append({"role": "assistant", "content": ans})
    if ss.chat and st.button("Clear chat"):
        ss.chat = []
        st.rerun()

# ---- audio overview
with tabs[1]:
    st.subheader("Audio overview")
    st.write("A two-host conversation that walks through your sources.")
    minutes = st.slider("Approximate length (minutes)", 2, 8, 4)

    def make_audio():
        title, turns = g.podcast_script(get_llm(), ctx(), focus, minutes)
        if not turns:
            raise LLMError("The model returned an empty script. Try again.")
        bar = st.progress(0.0, text="Recording voices…")
        audio = media.podcast_audio(turns, lambda p: bar.progress(p, text="Recording voices…"))
        bar.empty()
        return {"title": title, "turns": turns, "audio": audio}

    r = generate("audio", "audio overview", make_audio)
    if r:
        st.markdown(f"**{r['title']}**")
        st.audio(r["audio"], format="audio/mp3")
        st.download_button("Download MP3", r["audio"], "audio_overview.mp3", "audio/mpeg")
        with st.expander("Transcript"):
            for t in r["turns"]:
                who = "Host B" if str(t["speaker"]).upper().startswith("B") else "Host A"
                st.markdown(f"**{who}:** {t['text']}")

# ---- video overview
with tabs[2]:
    st.subheader("Video overview")
    st.write("A narrated slide video built from your sources.")
    n_slides = st.slider("Number of slides", 3, 10, 6)

    def make_video():
        title, slides = g.video_script(get_llm(), ctx(), focus, n_slides)
        if not slides:
            raise LLMError("The model returned no slides. Try again.")
        bar = st.progress(0.0, text="Rendering slides and narration…")
        mp4 = media.build_video(slides, title,
                                lambda p: bar.progress(p, text="Rendering slides and narration…"))
        bar.empty()
        return {"title": title, "slides": slides, "video": mp4}

    r = generate("video", "video overview", make_video)
    if r:
        st.markdown(f"**{r['title']}**")
        st.video(r["video"])
        st.download_button("Download MP4", r["video"], "video_overview.mp4", "video/mp4")
        with st.expander("Slide script"):
            for i, s in enumerate(r["slides"], 1):
                st.markdown(f"**{i}. {s.get('title', '')}**")
                for b in s.get("bullets", []):
                    st.markdown(f"- {b}")
                st.caption(s.get("narration", ""))

# ---- markdown documents
for idx, (key, label, fn) in enumerate([
        ("study", "Study guide", g.study_guide),
        ("brief", "Briefing doc", g.briefing)], start=3):
    with tabs[idx]:
        r = generate(key, label, lambda fn=fn: fn(get_llm(), ctx(), focus))
        if r:
            st.markdown(r)
            st.download_button("Download .md", r, f"{key}.md", "text/markdown", key=f"dl_{key}")

# ---- FAQ
with tabs[5]:
    r = generate("faq", "FAQ", lambda: g.faq(get_llm(), ctx(), focus))
    if r:
        for x in r:
            with st.expander(x["q"]):
                st.write(x["a"])
        st.download_button("Download .md", g.faq_markdown(r), "faq.md", "text/markdown")

# ---- Quiz
with tabs[6]:
    nq = st.slider("Questions", 4, 15, 8)

    def make_quiz():
        ss.quiz_checked = False
        for k in [k for k in ss if str(k).startswith("qz_")]:
            del ss[k]
        res = g.quiz(get_llm(), ctx(), nq, focus)
        if not res:
            raise LLMError("No valid questions came back. Try again.")
        return res

    r = generate("quiz", "quiz", make_quiz)
    if r:
        score = 0
        for i, q in enumerate(r):
            st.markdown(f"**{i + 1}. {q['q']}**")
            choice = st.radio("Answer", range(len(q["options"])), index=None,
                              format_func=lambda j, q=q: q["options"][j],
                              key=f"qz_{i}", label_visibility="collapsed",
                              disabled=ss.quiz_checked)
            if ss.quiz_checked:
                if choice == q["answer"]:
                    score += 1
                    st.success("Correct. " + q["explanation"])
                else:
                    st.error(f"Answer: {q['options'][q['answer']]}. {q['explanation']}")
        if not ss.quiz_checked:
            if st.button("Check answers"):
                ss.quiz_checked = True
                st.rerun()
        else:
            st.metric("Score", f"{score} / {len(r)}")
            if st.button("Try again"):
                ss.quiz_checked = False
                for i in range(len(r)):
                    ss.pop(f"qz_{i}", None)
                st.rerun()

# ---- Flashcards
with tabs[7]:
    def make_cards():
        ss.fc_i, ss.fc_flip = 0, False
        res = g.flashcards(get_llm(), ctx(), 12, focus)
        if not res:
            raise LLMError("No flashcards came back. Try again.")
        return res

    r = generate("cards", "flashcards", make_cards)
    if r:
        ss.fc_i = min(ss.fc_i, len(r) - 1)
        card = r[ss.fc_i]
        st.progress((ss.fc_i + 1) / len(r), text=f"Card {ss.fc_i + 1} of {len(r)}")
        with st.container(border=True):
            st.markdown(f"### {card['back'] if ss.fc_flip else card['front']}")
            st.caption("Answer" if ss.fc_flip else "Question")
        c1, c2, c3 = st.columns(3)
        if c1.button("← Previous", disabled=ss.fc_i == 0):
            ss.fc_i -= 1
            ss.fc_flip = False
            st.rerun()
        if c2.button("Flip"):
            ss.fc_flip = not ss.fc_flip
            st.rerun()
        if c3.button("Next →", disabled=ss.fc_i == len(r) - 1):
            ss.fc_i += 1
            ss.fc_flip = False
            st.rerun()

# ---- Mind map
with tabs[8]:
    r = generate("mind", "mind map", lambda: g.mindmap(get_llm(), ctx(), focus))
    if r:
        dot = g.mindmap_dot(r)
        st.graphviz_chart(dot, width="stretch")
        st.download_button("Download Graphviz .dot", dot, "mindmap.dot", "text/plain")

# ---- Timeline
with tabs[9]:
    r = generate("time", "timeline", lambda: g.timeline(get_llm(), ctx(), focus))
    if r:
        st.markdown(r)
        st.download_button("Download .md", r, "timeline.md", "text/markdown", key="dl_time")
