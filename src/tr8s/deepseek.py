"""
Layer 4, third backend — DeepSeek.

The tool registry is provider-neutral, so this is a transport for the same 52
tools rather than a second studio. It speaks DeepSeek's OpenAI-compatible
chat-completions API with function calling:

    https://api.deepseek.com/chat/completions

The default is `deepseek-flash` in non-thinking mode. Thinking mode is
available (`thinking=True`), but it is off by default: the assistant is driving
physical controls, where a two-second answer is worth more than a longer
chain-of-thought. When thinking is on with tools, DeepSeek requires every
turn's `reasoning_content` to be echoed back, which this module does.

Credentials, in order: the key pasted into the studio (kept in its settings
file, mode 600) or $DEEPSEEK_API_KEY. $DEEPSEEK_BASE_URL overrides the endpoint
for a local fixture in tests.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time

from . import config
from .chat import MAX_TURNS, SYSTEM, _mcp_name, execute_tool
from .tools import schemas

BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
MODELS = ("deepseek-flash", "deepseek-v4-pro")
MAX_TOKENS = 8192
KEY_NAME = "deepseek_api_key"


def base_url() -> str:
    return (os.environ.get("DEEPSEEK_BASE_URL") or BASE_URL).rstrip("/")


def saved_key() -> str | None:
    return config.load_settings().get(KEY_NAME) or None


def api_key() -> str | None:
    return saved_key() or os.environ.get("DEEPSEEK_API_KEY") or None


def key_hint(key: str | None) -> str | None:
    if not key:
        return None
    return (key[:6] + "…" + key[-4:]) if len(key) > 12 else "…"


def save_key(key: str | None):
    """Keep the key in the studio's own settings file, not in the shell."""
    key = (key or "").strip()
    if key and (len(key) < 16 or re.search(r"\s", key)):
        raise ValueError("that does not look like a DeepSeek API key")
    config.save_settings({KEY_NAME: key or None})
    try:
        os.chmod(config.settings_path(), 0o600)
    except OSError:
        pass


def available() -> tuple[bool, str]:
    try:
        import openai  # noqa: F401
    except ImportError:
        return False, ("the 'openai' package is not installed "
                       "(pip install '.[deepseek]')")
    if not api_key():
        return False, ("no DeepSeek API key: paste one below, or set "
                       "DEEPSEEK_API_KEY")
    return True, "ready"


def _client(key: str | None = None, timeout: float = 90.0):
    from openai import OpenAI
    return OpenAI(api_key=key or api_key(), base_url=base_url(), timeout=timeout)


def _schema(schema):
    """
    Registry JSON Schema -> the subset every OpenAI-compatible function-calling
    server accepts. Our schemas use `"type": ["integer", "string"]` for slots;
    that is valid JSON Schema but not a single type, so turn it into anyOf.
    """
    if isinstance(schema, list):
        return [_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, list):
            out["anyOf"] = [{"type": t} for t in v]
        elif k in ("properties", "$defs", "definitions") and isinstance(v, dict):
            out[k] = {kk: _schema(vv) for kk, vv in v.items()}
        elif isinstance(v, (dict, list)):
            out[k] = _schema(v)
        else:
            out[k] = v
    return out


def tool_specs() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": _mcp_name(t["name"]),
                "description": t["description"],
                "parameters": _schema(t["input_schema"]),
            },
        }
        for t in schemas()
    ]


def test_key(key: str | None = None) -> dict:
    """One real, minimal completion: proves the key, endpoint and model."""
    key = (key or api_key() or "").strip()
    if not key:
        return {"ok": False, "error": "paste a DeepSeek API key"}
    t0 = time.time()
    try:
        client = _client(key, timeout=25.0)
        r = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[{"role": "user", "content": "Reply with OK."}],
            max_tokens=4,
            extra_body={"thinking": {"type": "disabled"}},
        )
        ms = int((time.time() - t0) * 1000)
        return {"ok": True, "model": r.model or DEFAULT_MODEL, "ms": ms}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def status(chat=None) -> dict:
    k = api_key()
    st = {
        "provider": "deepseek",
        "backend": "deepseek",
        "model": (chat.model if chat is not None else
                  config.load_settings().get("deepseek_model") or DEFAULT_MODEL),
        "models": list(MODELS),
        "has_key": bool(k),
        "key_hint": key_hint(k),
        "thinking": bool(getattr(chat, "thinking", False)),
        "busy": bool(getattr(chat, "busy", False)),
    }
    if st["model"] not in MODELS:
        st["model"] = DEFAULT_MODEL
    return st


def _repair_tool_history(messages: list[dict]) -> tuple[list[dict], bool]:
    """
    Make a conversation acceptable to the API.

    DeepSeek rejects any assistant message with tool_calls that is not followed
    by exactly one tool message per tool_call_id. A turn interrupted between
    the assistant reply and its tool results, or two turns interleaving, leaves
    that hole and then every later request fails with a 400. The validation is
    on the history, so resetting the chat was the only cure; this repairs it
    instead, by adding a failed-result placeholder for every missing id and
    dropping tool messages that answer nothing.
    """
    out: list[dict] = []
    changed = False
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "tool":
            changed = True          # orphan result: no assistant call owns it
            i += 1
            continue
        out.append(m)
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            i += 1
            continue

        ids: list[str] = []
        for c in m["tool_calls"]:
            cid = c.get("id") if isinstance(c, dict) else getattr(c, "id", None)
            if cid:
                ids.append(cid)
        if not ids:
            out.pop()               # tool_calls with no usable ids: drop it
            changed = True
            i += 1
            continue

        seen: set[str] = set()
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "tool":
            tid = messages[j].get("tool_call_id")
            if tid in ids and tid not in seen:
                out.append(messages[j])
                seen.add(tid)
            else:
                changed = True      # duplicate or orphan result
            j += 1
        for cid in ids:
            if cid not in seen:
                out.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": ("Tool result missing (the turn was interrupted). "
                                "Treat this call as failed and continue."),
                })
                changed = True
        i = j
    return out, changed


class DeepSeekChat:
    """One conversation. Holds history so follow-ups work."""

    def __init__(self, model: str | None = None, context=None, client=None,
                 thinking: bool = False):
        if client is None:
            ok, why = available()
            if not ok:
                raise RuntimeError(why)
            client = _client()
        self.client = client
        self.model = model if model in MODELS else DEFAULT_MODEL
        self.context = context
        self.thinking = thinking
        self.messages: list[dict] = []
        self._cancel = threading.Event()
        self._busy = False

    # ------------------------------------------------------------- state

    @property
    def busy(self) -> bool:
        return self._busy

    def status(self) -> dict:
        return status(self)

    def set_model(self, model: str):
        if model in MODELS:
            self.model = model

    def reset(self):
        self.messages = []
        self._cancel.clear()

    def interrupt(self):
        # The HTTP request already in flight cannot be aborted through the SDK;
        # this stops the loop before the next model call or tool.
        self._cancel.set()

    # ------------------------------------------------------------- prompt

    def _system(self) -> str:
        if not self.context:
            return SYSTEM
        try:
            ctx = self.context() or ""
        except Exception:
            ctx = ""
        if not ctx:
            return SYSTEM
        return (SYSTEM + "\n\nWhat the studio can see right now:\n" + ctx +
                "\n\nUse this. Do not ask the user for what is already here.")

    def _request(self, messages):
        kw = dict(
            model=self.model,
            messages=messages,
            tools=tool_specs(),
            tool_choice="auto",
            max_tokens=MAX_TOKENS,
        )
        if self.thinking:
            kw["reasoning_effort"] = "high"
        else:
            kw["extra_body"] = {"thinking": {"type": "disabled"}}
        return self.client.chat.completions.create(**kw)

    @staticmethod
    def _assistant_message(message, calls=None) -> dict:
        """Wire format for the assistant turn, keeping reasoning for tools."""
        out = {"role": "assistant", "content": getattr(message, "content", None)}
        if calls is None:
            calls = getattr(message, "tool_calls", None)
        calls = list(calls or [])
        if calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name,
                                 "arguments": c.function.arguments or "{}"},
                }
                for c in calls
            ]
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning:
            out["reasoning_content"] = reasoning
        return out

    # --------------------------------------------------------------- turn

    def send(self, user_message: str, emit=None) -> str:
        def fire(ev):
            if emit:
                try:
                    emit(ev)
                except Exception:
                    pass

        self._cancel.clear()
        self._busy = True
        self.messages.append({"role": "user", "content": user_message})
        final_text: list[str] = []
        try:
            for _ in range(MAX_TURNS):
                if self._cancel.is_set():
                    fire({"type": "error", "message": "stopped"})
                    return "\n".join(final_text).strip() or "stopped"
                fire({"type": "thinking"})
                self.messages, _ = _repair_tool_history(self.messages)
                messages = ([{"role": "system", "content": self._system()}]
                            + self.messages)
                try:
                    response = self._request(messages)
                except Exception as e:
                    msg = f"{type(e).__name__}: {e}"
                    fire({"type": "error", "message": msg})
                    return msg

                choice = response.choices[0]
                message = choice.message
                # Materialise once: `_assistant_message` and the execution loop
                # must see the same list, never a consumed iterator.
                calls = list(getattr(message, "tool_calls", None) or [])
                self.messages.append(self._assistant_message(message, calls))

                content = getattr(message, "content", None)
                if content and content.strip():
                    final_text.append(content)
                    fire({"type": "text", "text": content})

                if not calls:
                    fire({"type": "done",
                          "stop_reason": getattr(choice, "finish_reason", None)})
                    return "\n".join(final_text).strip()

                for call in calls:
                    args = {}
                    parse_error = None
                    try:
                        args = json.loads(call.function.arguments or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("arguments were not an object")
                    except Exception as e:
                        parse_error = f"invalid tool arguments: {e}"
                    fire({"type": "tool", "name": call.function.name,
                          "input": args if not parse_error else
                          {"_raw": call.function.arguments}})
                    if parse_error:
                        payload, ok, summary = parse_error, False, parse_error
                    else:
                        payload, ok, summary = execute_tool(
                            call.function.name, args)
                    fire({"type": "result", "name": call.function.name,
                          "ok": ok, "summary": summary})
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": payload,
                    })

            fire({"type": "error", "message": f"stopped after {MAX_TURNS} turns"})
            return "\n".join(final_text).strip()
        finally:
            self._busy = False
