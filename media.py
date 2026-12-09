"""Text-to-speech, slide rendering and video assembly."""
import asyncio
import io
import os
import subprocess
import tempfile
import textwrap

from PIL import Image, ImageDraw, ImageFont

VOICES = {"A": "en-US-AndrewNeural", "B": "en-US-AvaNeural"}
NARRATOR = "en-US-AriaNeural"


class MediaError(Exception):
    pass


# ---------- speech ----------
async def _edge(text, voice):
    import edge_tts
    buf = bytearray()
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            buf += chunk["data"]
    return bytes(buf)


def synth(text: str, voice: str = NARRATOR) -> bytes:
    """MP3 bytes. Tries Microsoft Edge voices, falls back to Google TTS."""
    text = text.strip()
    if not text:
        return b""
    try:
        data = asyncio.run(_edge(text, voice))
        if data:
            return data
    except Exception:
        pass
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text, lang="en").write_to_fp(buf)
        return buf.getvalue()
    except Exception as e:
        raise MediaError(f"Text-to-speech failed (no internet access to TTS?): {e}")


def podcast_audio(turns, progress=None) -> bytes:
    out = b""
    for i, t in enumerate(turns):
        voice = VOICES["B"] if str(t.get("speaker", "A")).upper().startswith("B") else VOICES["A"]
        out += synth(t["text"], voice)
        if progress:
            progress((i + 1) / len(turns))
    return out


# ---------- slides ----------
def _font(size, bold=False):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold
              else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def _wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


PALETTE = [("#12332b", "#f3e9c9"), ("#1d2a44", "#f6efe0"), ("#3a2230", "#f7e8d9"),
           ("#27311f", "#efe8cf"), ("#2b2b2b", "#f1ecdf"), ("#1f3b3d", "#f4ead2")]


def render_slide(title, bullets, idx, total, deck_title="") -> Image.Image:
    bg, fg = PALETTE[idx % len(PALETTE)]
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 18, H], fill=fg)
    first = idx == 0
    tfont = _font(64 if first else 46, bold=True)
    y = 250 if first and not bullets else 70
    for line in _wrap(d, title, tfont, W - 160):
        d.text((80, y), line, font=tfont, fill=fg)
        y += tfont.size + 12
    y += 30
    bfont = _font(32)
    for b in bullets[:5]:
        lines = _wrap(d, b, bfont, W - 220)
        d.ellipse([84, y + 14, 98, y + 28], fill=fg)
        for l in lines:
            d.text((120, y), l, font=bfont, fill=fg)
            y += 44
        y += 14
    d.text((80, H - 50), f"{deck_title[:60]}", font=_font(20), fill=fg)
    d.text((W - 140, H - 50), f"{idx + 1} / {total}", font=_font(20), fill=fg)
    return img


# ---------- video ----------
def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def build_video(slides, deck_title="", progress=None) -> bytes:
    """slides: list of dicts with title, bullets, narration. Returns MP4 bytes."""
    if not slides:
        raise MediaError("No slides to render.")
    ff = _ffmpeg()
    with tempfile.TemporaryDirectory() as tmp:
        segs = []
        for i, s in enumerate(slides):
            img = render_slide(s.get("title", ""), s.get("bullets", []) or [],
                               i, len(slides), deck_title)
            png, mp3, seg = (os.path.join(tmp, f"{i}.{e}") for e in ("png", "mp3", "mp4"))
            img.save(png)
            with open(mp3, "wb") as f:
                f.write(synth(s.get("narration") or s.get("title", "")))
            r = subprocess.run(
                [ff, "-y", "-loop", "1", "-framerate", "2", "-i", png, "-i", mp3,
                 "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", "10",
                 "-c:a", "aac", "-ar", "44100", "-ac", "2", "-shortest", seg],
                capture_output=True, text=True)
            if r.returncode != 0:
                raise MediaError(f"ffmpeg failed on slide {i + 1}: {r.stderr[-300:]}")
            segs.append(seg)
            if progress:
                progress((i + 1) / (len(slides) + 1))
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{p}'\n" for p in segs)
        out = os.path.join(tmp, "out.mp4")
        r = subprocess.run([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst,
                            "-c", "copy", "-movflags", "+faststart", out],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise MediaError(f"ffmpeg concat failed: {r.stderr[-300:]}")
        if progress:
            progress(1.0)
        with open(out, "rb") as f:
            return f.read()
