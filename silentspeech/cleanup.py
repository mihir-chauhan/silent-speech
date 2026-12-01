"""Turn the model's raw upper-case words into typeable text.

`basic` is deterministic and always on. `llm` is optional: it asks a local Ollama model to
add punctuation and fix obviously misread words, and falls back to `basic` if Ollama is not
running, so typing never blocks on it.
"""
import re

_I_WORDS = re.compile(r"\bi('m|'ll|'d|'ve)?\b")


def basic(raw: str) -> str:
    text = " ".join(raw.lower().split())
    if not text:
        return ""
    text = _I_WORDS.sub(lambda m: "I" + (m.group(1) or ""), text)
    text = text[0].upper() + text[1:]
    if text[-1] not in ".?!":
        words = text.lower().split()
        wh = {"what", "what's", "where", "where's", "when", "why", "who", "who's", "how", "how's", "which"}
        aux = {"is", "isn't", "are", "aren't", "am", "was", "were", "do", "does", "did", "don't", "can",
               "can't", "could", "would", "will", "should", "shall", "have", "has"}
        subj = {"you", "i", "we", "they", "he", "she", "it", "there", "this", "that", "the", "your", "my"}
        # "do you ..." is a question, "do not send that" is not
        q = words[0] in wh or (words[0] in aux and len(words) > 1 and words[1] in subj)
        text += "?" if q else "."
    return text


PROMPT = ("You fix the output of a lip-reading model. The input is all caps and may contain words "
          "that were misread because they look alike on the lips (p/b/m, f/v, t/d/n). Return only "
          "the corrected sentence with normal casing and punctuation. Change as few words as "
          "possible and never add new content.")


def llm(raw: str, model: str = "qwen3:4b-instruct", timeout: float = 20.0) -> str:
    try:
        import ollama
        client = ollama.Client(timeout=timeout)
        r = client.chat(model=model, messages=[{"role": "system", "content": PROMPT},
                                                {"role": "user", "content": raw}],
                        options={"temperature": 0})
        out = r["message"]["content"].strip().strip('"')
        return out or basic(raw)
    except Exception as e:  # Ollama missing or not running: keep working without it
        print(f"[cleanup] LLM unavailable ({type(e).__name__}: {e}); using basic casing", flush=True)
        return basic(raw)
