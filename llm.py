"""Thin wrapper around the Groq API with retries and JSON parsing."""
import json
import re
import time

from groq import Groq, RateLimitError, APIStatusError, APIConnectionError

MODELS = {
    "Llama 3.3 70B (best quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (fast, higher free limits)": "llama-3.1-8b-instant",
}


class LLMError(Exception):
    """Raised with a human-readable message that the UI can show."""


class LLM:
    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise LLMError("Add your Groq API key in the sidebar first.")
        self.model = model
        self.client = Groq(api_key=api_key)

    def chat(self, messages, temperature=0.4, max_tokens=2500, json_mode=False) -> str:
        kwargs = dict(model=self.model, messages=messages,
                      temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        last = None
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except RateLimitError as e:
                last = e
                time.sleep(min(8 * (attempt + 1), 30))
            except APIConnectionError as e:
                last = e
                time.sleep(2 * (attempt + 1))
            except APIStatusError as e:
                if e.status_code == 401:
                    raise LLMError("Groq rejected the API key (401). Check it and try again.")
                if e.status_code == 413:
                    raise LLMError("The sources are too large for this model's rate limit. "
                                   "Lower 'Context size' in the sidebar or switch model.")
                last = e
                break
        raise LLMError(f"Groq request failed: {last}")

    def json(self, system: str, user: str, max_tokens=3500, temperature=0.3):
        msgs = [{"role": "system", "content": system + "\nReturn ONLY valid JSON."},
                {"role": "user", "content": user}]
        raw = self.chat(msgs, temperature=temperature, max_tokens=max_tokens, json_mode=True)
        return parse_json(raw)


def parse_json(raw: str):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", raw, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise LLMError("The model returned malformed JSON. Please try again.")
