"""Every Studio output: prompts + post-processing."""
from llm import LLM

BASE = ("You are a careful research assistant. Use ONLY the provided source material. "
        "Never invent facts. If the sources don't cover something, leave it out.")


def _ask(llm: LLM, task: str, ctx: str, focus: str = "", max_tokens=2500) -> str:
    focus_line = f"\nFocus especially on: {focus}" if focus.strip() else ""
    return llm.chat([
        {"role": "system", "content": BASE},
        {"role": "user", "content": f"SOURCES:\n{ctx}\n\nTASK:\n{task}{focus_line}"},
    ], max_tokens=max_tokens)


def chat_answer(llm: LLM, question: str, ctx: str, history) -> str:
    sys = (BASE + " Answer the question using the sources. Cite sources inline like "
           "[Source name #n]. If the answer isn't in the sources, say so plainly.")
    msgs = [{"role": "system", "content": sys}]
    msgs += history[-6:]
    msgs.append({"role": "user", "content": f"SOURCES:\n{ctx}\n\nQUESTION: {question}"})
    return llm.chat(msgs, max_tokens=1500)


def study_guide(llm, ctx, focus=""):
    return _ask(llm, "Write a study guide in Markdown with these sections: ## Overview, "
                "## Key Concepts (term + clear definition), ## Important Details, "
                "## Short-Answer Practice Questions (5, with answers after a '---'), "
                "## Glossary.", ctx, focus, 3000)


def briefing(llm, ctx, focus=""):
    return _ask(llm, "Write an executive briefing document in Markdown: ## Executive Summary "
                "(3-4 sentences), ## Key Findings (bullets), ## Supporting Evidence, "
                "## Risks & Open Questions, ## Recommended Next Steps.", ctx, focus, 2500)


def timeline(llm, ctx, focus=""):
    return _ask(llm, "Build a chronological timeline in Markdown (dated bullet list, oldest "
                "first) followed by a '## Cast of Characters' list of key people/entities. "
                "If the sources contain no dates, say so and order events logically.",
                ctx, focus, 2000)


def faq(llm, ctx, focus=""):
    data = llm.json(BASE, f"SOURCES:\n{ctx}\n\nCreate 8-10 frequently asked questions a newcomer "
                    f"would ask, with concise answers. {focus}\n"
                    'Format: {"faq":[{"q":"...","a":"..."}]}')
    return data.get("faq", [])


def quiz(llm, ctx, n=8, focus=""):
    data = llm.json(BASE, f"SOURCES:\n{ctx}\n\nWrite {n} multiple-choice questions. {focus}\n"
                    'Format: {"questions":[{"q":"...","options":["A","B","C","D"],'
                    '"answer":0,"explanation":"..."}]} where answer is the 0-based index '
                    "of the correct option. Exactly 4 options, one correct.")
    out = []
    for q in data.get("questions", []):
        opts = q.get("options", [])
        ans = q.get("answer", 0)
        if isinstance(ans, str) and ans.isdigit():
            ans = int(ans)
        if len(opts) >= 2 and isinstance(ans, int) and 0 <= ans < len(opts):
            out.append({"q": q["q"], "options": opts, "answer": ans,
                        "explanation": q.get("explanation", "")})
    return out


def flashcards(llm, ctx, n=12, focus=""):
    data = llm.json(BASE, f"SOURCES:\n{ctx}\n\nCreate {n} flashcards. {focus}\n"
                    'Format: {"cards":[{"front":"...","back":"..."}]}')
    return [c for c in data.get("cards", []) if "front" in c and "back" in c]


def mindmap(llm, ctx, focus=""):
    return llm.json(BASE, f"SOURCES:\n{ctx}\n\nBuild a mind map. {focus}\n"
                    'Format: {"title":"central topic","children":[{"title":"branch",'
                    '"children":[{"title":"leaf"}]}]}. 4-7 branches, up to 4 leaves each, '
                    "max depth 3, titles under 6 words.")


def mindmap_dot(tree) -> str:
    colors = ["#1f6f5c", "#c2693a", "#3b5b92", "#8a4f7d", "#7a8b2e", "#a33b4b", "#2f7f8f"]
    lines = ["digraph G {", "rankdir=LR;", 'bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", '
             'fontcolor="white", penwidth=0, margin="0.18,0.1"];',
             'edge [color="#99a39e", arrowhead=none];']
    counter = [0]

    def esc(s):
        return str(s).replace('"', "'").replace("\\", "")

    def walk(node, parent, depth, color):
        counter[0] += 1
        nid = f"n{counter[0]}"
        fill = "#1d2421" if depth == 0 else color
        size = {0: 18, 1: 15}.get(depth, 12)
        lines.append(f'{nid} [label="{esc(node.get("title", ""))}", fillcolor="{fill}", '
                     f'fontsize={size}];')
        if parent:
            lines.append(f"{parent} -> {nid};")
        for i, ch in enumerate(node.get("children", []) or []):
            c = colors[i % len(colors)] if depth == 0 else color
            walk(ch, nid, depth + 1, c)

    walk(tree, None, 0, "#1d2421")
    lines.append("}")
    return "\n".join(lines)


def faq_markdown(items):
    return "\n\n".join(f"**Q{i}. {x['q']}**\n\n{x['a']}" for i, x in enumerate(items, 1))


def podcast_script(llm, ctx, focus="", minutes=5):
    words = minutes * 150
    data = llm.json(
        BASE,
        f"SOURCES:\n{ctx}\n\nWrite a lively two-host podcast episode (~{words} words) that "
        f"explains these sources to a curious listener. Host A is the enthusiastic guide, "
        f"Host B asks sharp questions and adds analogies. Natural spoken language, no stage "
        f"directions, no markdown. {focus}\n"
        'Format: {"title":"...","turns":[{"speaker":"A","text":"..."},{"speaker":"B","text":"..."}]}',
        max_tokens=4000, temperature=0.6)
    turns = [t for t in data.get("turns", []) if t.get("text")]
    return data.get("title", "Audio Overview"), turns


def video_script(llm, ctx, focus="", slides=6):
    data = llm.json(
        BASE,
        f"SOURCES:\n{ctx}\n\nCreate a {slides}-slide explainer video. Slide 1 is a title slide. "
        f"Each slide has a short title, 2-4 bullets (max 12 words each) and a 40-70 word "
        f"spoken narration. {focus}\n"
        'Format: {"title":"...","slides":[{"title":"...","bullets":["..."],"narration":"..."}]}',
        max_tokens=3500, temperature=0.5)
    return data.get("title", "Video Overview"), data.get("slides", [])
