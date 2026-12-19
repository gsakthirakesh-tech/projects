"""Gemini calls: document classification, follow-up question rewriting, and cited answers."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .retrieval import RetrievedChunk

log = logging.getLogger(__name__)

_CITATION_RULES = """\
- Cite every statement that comes from the excerpts with the excerpt number in square brackets \
right after it, e.g. "Claims are due within 30 days [2]." Use several markers like [1][3] when a \
statement draws on several excerpts. Only cite numbers that exist.
- For every excerpt you cite, add an entry to "citations" with the excerpt number and a short \
quote copied word-for-word from that excerpt that supports your statement.
- If excerpts conflict, point out the conflict and cite both.
- Be concise: lead with the direct answer, then supporting detail. Use short Markdown bullet \
lists when listing several items."""

# Strict mode: for policy look-ups where answers must come only from the documents.
ANSWER_SYSTEM_STRICT = f"""You are an enterprise knowledge assistant. You answer questions \
using only the numbered document excerpts supplied with each question.

Rules:
{_CITATION_RULES}
- If the excerpts do not contain the answer, say so plainly in "answer", leave "citations" \
empty, and do not fill gaps from general knowledge or your own inferences."""

# Default mode: grounded in the documents, but free to reason over them and to use general
# knowledge, as long as the reader can always tell which is which.
ANSWER_SYSTEM = f"""You are a helpful knowledge assistant. Each question comes with numbered \
excerpts retrieved from the user's own documents (there may be none). Use them as your primary \
source, and answer the whole question.

Rules:
{_CITATION_RULES}
- You may analyse, compare, summarise and draw conclusions from the excerpts — for example, \
recommend job roles that fit the skills in a resume, or point out risks in a contract. Base the \
reasoning on cited facts and make clear it is your assessment (e.g. "Based on these skills, \
suitable roles include…").
- If the question, or part of it, is not covered by the excerpts, answer that part from general \
knowledge, but label it clearly (e.g. "The documents don't cover this; in general, …") and \
do not attach citations to it.
- If the excerpts only mention a topic (e.g. list it as a skill or a syllabus item) without \
explaining it, and the user asks what it is or how it works, give a real explanation from \
general knowledge (labelled as such), then mention where it appears in the documents with \
citations. Don't answer a "what is" question only with where the term appears.
- Never present general knowledge or your own inferences as if they came from the documents."""

REWRITE_SYSTEM = """You rewrite a user's latest message into a standalone search query for a \
document search engine. Use the conversation so far to resolve pronouns and references \
("it", "that policy", "the second one"). Keep key terms, names and numbers. Output only the \
rewritten query on a single line, with no preamble."""

CLASSIFY_SYSTEM = """You classify enterprise documents. Read the excerpt from the start of a \
document and choose the single best category from the allowed list. Also give a confidence \
between 0 and 1, a one-to-two sentence summary, and up to 5 short topical tags."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "integer"},
                    "quote": {"type": "string"},
                },
                "required": ["source", "quote"],
            },
        },
    },
    "required": ["answer", "citations"],
}

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Citation:
    number: int
    document_id: str
    filename: str
    page: int
    cited_text: str
    chunk_id: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Answer:
    text: str  # answer with [n] markers
    citations: list[Citation] = field(default_factory=list)
    stop_reason: str | None = None
    model: str | None = None


@dataclass
class Classification:
    category: str
    confidence: float
    summary: str
    tags: list[str]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


_RETRYABLE = {429, 500, 502, 503, 504}  # overloaded / rate limited: try the next model
# How long to skip a model after it fails: quota errors last longer than overload spikes.
_COOLDOWN_S = {429: 300.0}
_DEFAULT_COOLDOWN_S = 90.0


def _error_code(exc: BaseException):
    if isinstance(exc, (httpx2.TimeoutException, TimeoutError)):
        return "timeout"
    return getattr(exc, "code", None)


class GeminiClient:
    """Gemini wrapper that stays fast when individual models are overloaded.

    * Models that just failed (503 / 429 / timeout) are skipped for a cool-down period, so
      later requests go straight to a model that is working.
    * Hedged requests: if the current model hasn't answered within ``hedge_after`` seconds,
      the next model is asked in parallel and the first good answer wins.
    """

    def __init__(self, model: str, client: genai.Client | None = None,
                 fallback_models: list[str] | None = None, *, hedge_after: float = 6.0,
                 timeout_s: float = 45.0, utility_thinking: str | None = "LOW",
                 answer_thinking: str | None = None):
        # genai.Client() reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment.
        self.client = client or genai.Client(http_options=types.HttpOptions(
            timeout=int(timeout_s * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),  # failover handles retries
        ))
        self.model = model
        self.fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self.hedge_after = hedge_after
        self.utility_thinking = utility_thinking
        self.answer_thinking = answer_thinking
        self.last_model_used: str | None = None
        self._cooldown_until: dict[str, float] = {}
        self._no_thinking: set[str] = set()  # models that reject thinking_config
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="gemini")

    # ------------------------------------------------------------------ plumbing

    def _model_order(self) -> list[str]:
        """Configured order, but models in cool-down go last (soonest-recovering first)."""
        now = time.monotonic()
        models = [self.model, *self.fallback_models]
        with self._lock:
            ready = [m for m in models if self._cooldown_until.get(m, 0) <= now]
            cooling = sorted((m for m in models if m not in ready),
                             key=lambda m: self._cooldown_until[m])
        return ready + cooling

    def _mark_failed(self, model: str, code) -> None:
        with self._lock:
            self._cooldown_until[model] = time.monotonic() + _COOLDOWN_S.get(code, _DEFAULT_COOLDOWN_S)

    def _mark_ok(self, model: str) -> None:
        with self._lock:
            self._cooldown_until.pop(model, None)

    def _call(self, model: str, contents, config: dict, thinking: str | None):
        cfg = dict(config)
        use_thinking = thinking and model not in self._no_thinking
        if use_thinking:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=thinking)
        try:
            return self.client.models.generate_content(
                model=model, contents=contents, config=types.GenerateContentConfig(**cfg))
        except genai_errors.ClientError as exc:
            if use_thinking and exc.code == 400 and "think" in str(exc).lower():
                with self._lock:
                    self._no_thinking.add(model)  # unsupported level: retry without it
                return self._call(model, contents, config, None)
            raise

    def _generate(self, contents, *, system: str, schema: dict | None = None,
                  temperature: float = 0.2, thinking: str | None = None):
        config = {"system_instruction": system, "temperature": temperature}
        if schema:
            config |= {"response_mime_type": "application/json", "response_json_schema": schema}

        order = self._model_order()
        pending: dict = {}
        next_idx = 0
        last_error: BaseException | None = None

        def launch() -> None:
            nonlocal next_idx
            model = order[next_idx]
            next_idx += 1
            pending[self._pool.submit(self._call, model, contents, config, thinking)] = model

        launch()
        while pending:
            can_hedge = next_idx < len(order)
            done, _ = wait(pending, timeout=self.hedge_after if can_hedge else None,
                           return_when=FIRST_COMPLETED)
            if not done:  # current model is slow: ask the next one in parallel
                log.info("Gemini %s is slow; also asking %s", ", ".join(pending.values()),
                         order[next_idx])
                launch()
                continue
            for fut in done:
                model = pending.pop(fut)
                try:
                    response = fut.result()
                except Exception as exc:
                    code = _error_code(exc)
                    if code != "timeout" and code not in _RETRYABLE:
                        raise  # e.g. invalid key or bad request: another model won't help
                    log.warning("Gemini model %s unavailable (%s)", model, code)
                    self._mark_failed(model, code)
                    last_error = exc
                    if not pending and next_idx < len(order):
                        launch()
                    continue
                self._mark_ok(model)
                self.last_model_used = model
                return response
        assert last_error is not None
        raise last_error

    @staticmethod
    def _text(response) -> str:
        return (response.text or "").strip()  # None when the response was blocked

    @staticmethod
    def _finish_reason(response) -> str | None:
        cands = getattr(response, "candidates", None) or []
        reason = getattr(cands[0], "finish_reason", None) if cands else None
        return getattr(reason, "name", None) or (str(reason) if reason else None)

    # ------------------------------------------------------------------ classification

    def classify(self, filename: str, excerpt: str, categories: list[str]) -> Classification:
        schema = {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": categories},
                "confidence": {"type": "number"},
                "summary": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["category", "confidence", "summary", "tags"],
        }
        response = self._generate(
            f"Allowed categories: {', '.join(categories)}\n\n"
            f"Filename: {filename}\n\n<excerpt>\n{excerpt}\n</excerpt>",
            system=CLASSIFY_SYSTEM, schema=schema, temperature=0.0,
            thinking=self.utility_thinking,
        )
        text = self._text(response)
        if not text:
            return Classification("Other", 0.0, "Classification was blocked or empty.", [])
        data = json.loads(text)
        category = data.get("category") if data.get("category") in categories else "Other"
        return Classification(
            category=category,
            confidence=max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
            summary=str(data.get("summary", "")).strip(),
            tags=[str(t).strip() for t in data.get("tags", [])][:5],
        )

    # ------------------------------------------------------------------ query rewriting

    def rewrite_query(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        transcript = "\n".join(f"{m['role'].upper()}: {m['content'][:1500]}" for m in history)
        response = self._generate(
            f"<conversation>\n{transcript}\n</conversation>\n\nLatest message: {question}",
            system=REWRITE_SYSTEM, temperature=0.0, thinking=self.utility_thinking,
        )
        lines = self._text(response).splitlines()
        return lines[0].strip() if lines and lines[0].strip() else question

    # ------------------------------------------------------------------ answering

    def answer(self, question: str, chunks: list[RetrievedChunk], history: list[dict],
               strict: bool = False) -> Answer:
        if not chunks and strict:
            return Answer(
                "I couldn't find anything relevant in the knowledge base for that question. "
                "Try rephrasing it, widening the filters, or uploading the relevant documents."
            )

        excerpts = "\n\n".join(
            f'<excerpt number="{i}" source="{rc.chunk.filename}" page="{rc.chunk.page}" '
            f'category="{rc.chunk.category or "Uncategorised"}">\n{rc.chunk.text}\n</excerpt>'
            for i, rc in enumerate(chunks, start=1)
        ) or "(No relevant excerpts were found in the user's documents.)"
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user",
             "parts": [{"text": m["content"]}]}
            for m in history
        ]
        contents.append({"role": "user", "parts": [
            {"text": f"{excerpts}\n\nQuestion: {question}"}
        ]})

        response = self._generate(contents, system=ANSWER_SYSTEM_STRICT if strict else ANSWER_SYSTEM,
                                  schema=ANSWER_SCHEMA, thinking=self.answer_thinking)
        text = self._text(response)
        if not text:
            return Answer("Gemini returned no answer (the request may have been blocked by "
                          "safety filters).", stop_reason=self._finish_reason(response),
                          model=self.last_model_used)
        data = json.loads(text)
        return self._render(data, chunks, self._finish_reason(response), self.last_model_used)

    @staticmethod
    def _render(data: dict, chunks: list[RetrievedChunk], stop_reason=None,
                model=None) -> Answer:
        """Renumber [n] markers in order of appearance and attach verified quotes."""
        raw = str(data.get("answer", "")).strip()
        quotes: dict[int, list[str]] = {}
        for c in data.get("citations") or []:
            try:
                quotes.setdefault(int(c["source"]), []).append(str(c["quote"]).strip())
            except (KeyError, TypeError, ValueError):
                continue

        renumber: dict[int, int] = {}
        citations: list[Citation] = []

        def cite(src: int) -> str | None:
            if not 1 <= src <= len(chunks):
                return None  # model cited an excerpt that doesn't exist: drop the marker
            if src not in renumber:
                rc = chunks[src - 1].chunk
                chunk_norm = _norm(rc.text)
                verified = [q for q in quotes.get(src, []) if q and _norm(q) in chunk_norm]
                snippet = rc.text[:200] + ("…" if len(rc.text) > 200 else "")
                cited = verified[0] if verified else snippet
                # Overlapping chunks can yield the same quote from the same page: reuse its number.
                same = next((c for c in citations if c.document_id == rc.document_id
                             and c.page == rc.page and _norm(c.cited_text) == _norm(cited)), None)
                if same:
                    renumber[src] = same.number
                else:
                    renumber[src] = len(citations) + 1
                    citations.append(Citation(
                        number=renumber[src], document_id=rc.document_id, filename=rc.filename,
                        page=rc.page, cited_text=cited, chunk_id=rc.id,
                    ))
            return f"[{renumber[src]}]"

        def replace(m: re.Match) -> str:
            nums = [int(n) for n in re.split(r"\s*,\s*", m.group(1))]
            markers = dict.fromkeys(filter(None, (cite(n) for n in nums)))  # dedupe, keep order
            return "".join(markers)

        text = _MARKER.sub(replace, raw)
        text = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", text)  # "[2][2]" after merging -> "[2]"
        return Answer(text, citations, stop_reason, model)
