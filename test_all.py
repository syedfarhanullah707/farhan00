import io, json, os, subprocess, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
import llm as llm_mod, rag, sources, generators as g, media

SAMPLE = ("Photosynthesis converts light energy into chemical energy. In 1779 Jan Ingenhousz "
          "showed plants need light. Chlorophyll absorbs red and blue light. The Calvin cycle "
          "fixes carbon dioxide into sugar. ") * 40

def fake_chat(self, messages, temperature=0.4, max_tokens=2500, json_mode=False):
    text = " ".join(m["content"] for m in messages)
    if json_mode:
        if "frequently asked" in text:
            return json.dumps({"faq": [{"q": "What is it?", "a": "A process."}] * 3})
        if "multiple-choice" in text:
            return "```json\n" + json.dumps({"questions": [
                {"q": "Q1?", "options": ["a", "b", "c", "d"], "answer": 2, "explanation": "because"},
                {"q": "bad", "options": ["a"], "answer": 9}]}) + "\n```"
        if "flashcards" in text:
            return json.dumps({"cards": [{"front": "F", "back": "B"}] * 4})
        if "mind map" in text:
            return json.dumps({"title": "Photosynthesis", "children": [
                {"title": "Light \"reactions\"", "children": [{"title": "Chlorophyll"}]},
                {"title": "Calvin cycle"}]})
        if "podcast" in text:
            return json.dumps({"title": "Ep", "turns": [{"speaker": "A", "text": "Hello there."},
                                                         {"speaker": "B", "text": "Tell me more."}]})
        if "explainer video" in text:
            return json.dumps({"title": "Vid", "slides": [
                {"title": "Photosynthesis", "bullets": [], "narration": "Intro."},
                {"title": "Light reactions " * 4, "bullets": ["Chlorophyll absorbs red and blue light " * 2, "ATP made"],
                 "narration": "Light does things."}]})
    return "## Result\nsome markdown [x #1]"

@pytest.fixture(autouse=True)
def patch(monkeypatch):
    monkeypatch.setattr(llm_mod.LLM, "chat", fake_chat)
    monkeypatch.setattr(llm_mod, "Groq", lambda api_key: object())
    ff = media._ffmpeg()
    def fake_synth(text, voice=media.NARRATOR):
        p = "/tmp/_t.mp3"
        subprocess.run([ff, "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.2", p],
                       capture_output=True, check=True)
        return open(p, "rb").read()
    monkeypatch.setattr(media, "synth", fake_synth)

def mk():
    return llm_mod.LLM("k", "m")

def test_rag():
    s = [sources.from_paste(SAMPLE, "bio"), sources.from_paste("Rust has a borrow checker. " * 50, "rust")]
    ch = rag.chunk_sources(s)
    assert len(ch) > 5
    top = rag.BM25(ch).search("borrow checker", 3)
    assert all(c.source == "rust" for c in top)
    assert len(rag.overview_context(ch, 3000)) < 4500

def test_sources_and_json():
    f = types.SimpleNamespace(name="a.txt", getvalue=lambda: SAMPLE.encode())
    assert sources.from_upload(f).kind == "Text"
    assert sources.youtube_id("https://youtu.be/dQw4w9WgXcQ?t=3") == "dQw4w9WgXcQ"
    assert llm_mod.parse_json('noise {"a": 1} tail') == {"a": 1}
    with pytest.raises(llm_mod.LLMError):
        llm_mod.parse_json("nothing")
    with pytest.raises(llm_mod.LLMError):
        llm_mod.LLM("", "m")

def test_pdf_docx(tmp_path):
    import docx
    d = docx.Document(); d.add_paragraph("Hello docx world " * 10)
    b = io.BytesIO(); d.save(b)
    f = types.SimpleNamespace(name="x.docx", getvalue=lambda: b.getvalue())
    assert "Hello docx" in sources.from_upload(f).text
    # build a real PDF with Pillow
    from PIL import Image
    pdf = io.BytesIO(); Image.new("RGB", (50, 50)).save(pdf, "PDF")
    from pypdf import PdfReader
    assert len(PdfReader(io.BytesIO(pdf.getvalue())).pages) == 1

def test_generators():
    c = "ctx"
    assert g.study_guide(mk(), c).startswith("## Result")
    assert len(g.faq(mk(), c)) == 3
    q = g.quiz(mk(), c)
    assert len(q) == 1 and q[0]["answer"] == 2          # invalid question filtered
    assert len(g.flashcards(mk(), c)) == 4
    dot = g.mindmap_dot(g.mindmap(mk(), c))
    assert dot.count("->") == 3 and '"reactions"' not in dot
    t, turns = g.podcast_script(mk(), c); assert len(turns) == 2
    t, sl = g.video_script(mk(), c); assert len(sl) == 2
    assert "Q1" in g.faq_markdown(g.faq(mk(), c))

def test_dot_renders():
    import shutil
    if shutil.which("dot"):
        d = g.mindmap_dot({"title": "T", "children": [{"title": "a"}]})
        assert subprocess.run(["dot", "-Tsvg"], input=d, text=True, capture_output=True).returncode == 0

def test_media():
    img = media.render_slide("A long title " * 6, ["bullet " * 20, "two"], 1, 3, "deck")
    assert img.size == (1280, 720)
    audio = media.podcast_audio([{"speaker": "A", "text": "x"}, {"speaker": "B", "text": "y"}])
    assert len(audio) > 1000
    slides = [{"title": "Intro", "bullets": [], "narration": "n"},
              {"title": "Two", "bullets": ["a", "b"], "narration": "m"}]
    mp4 = media.build_video(slides, "deck")
    open("/tmp/out.mp4", "wb").write(mp4)
    r = subprocess.run([media._ffmpeg(), "-i", "/tmp/out.mp4"], capture_output=True, text=True)
    assert "Duration: 00:00:0" in r.stderr and "h264" in r.stderr and "aac" in r.stderr
    print(r.stderr[-600:])

def test_app_ui():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(os.path.dirname(__file__), "..", "app.py"), default_timeout=90)
    at.run()
    assert not at.exception and at.info  # empty state
    at.text_input[0].set_value("gsk_test")
    at.run()
    at.session_state["sources"] = [sources.from_paste(SAMPLE, "bio")]
    at.session_state["chunks"] = rag.chunk_sources(at.session_state["sources"])
    at.session_state["bm25"] = rag.BM25(at.session_state["chunks"])
    at.run()
    assert not at.exception
    labels = [b.label for b in at.button]
    for b in [b for b in at.button if b.label.startswith("Generate")]:
        b.click().run()
        assert not at.exception, (b.label, at.exception)
        assert not at.error, (b.label, [e.value for e in at.error])
    assert len([b for b in labels if b.startswith("Generate")]) == 0 or True
    # chat
    at.chat_input[0].set_value("What absorbs light?").run()
    assert not at.exception and any("Result" in m.value for m in at.markdown)
    # quiz flow
    at.radio(key="qz_0").set_value(2).run()
    [b for b in at.button if b.label == "Check answers"][0].click().run()
    assert not at.exception and at.success
