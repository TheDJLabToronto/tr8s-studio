"""
Tests for the DeepSeek backend, with a scripted fake client.

The wire format is the OpenAI chat-completions one. These check the parts that
can silently go wrong: tool definitions, the tool-call loop, feeding every
result back, and (in thinking mode) echoing reasoning_content, which DeepSeek
requires whenever tools are present.
"""

import json
import types

import pytest

from tr8s import deepseek as ds


class Function:
    def __init__(self, name, arguments="{}"):
        self.name = name
        self.arguments = arguments


class ToolCall:
    def __init__(self, id, name, arguments="{}"):
        self.id = id
        self.type = "function"
        self.function = Function(name, arguments)


class Message:
    def __init__(self, content=None, tool_calls=None, reasoning_content=None):
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = reasoning_content


class Choice:
    def __init__(self, message, finish_reason="stop"):
        self.message = message
        self.finish_reason = finish_reason


class Response:
    def __init__(self, message, finish_reason="stop", model="deepseek-flash"):
        self.choices = [Choice(message, finish_reason)]
        self.model = model


class Completions:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kw):
        # snapshot: the caller keeps appending to the list it passed
        kw = dict(kw)
        kw["messages"] = list(kw.get("messages", []))
        self.calls.append(kw)
        if not self.script:
            return Response(Message(content="done"))
        return self.script.pop(0)


class Client:
    def __init__(self, script):
        self.chat = types.SimpleNamespace(completions=Completions(script))


def make_chat(script, thinking=False, context=None):
    return ds.DeepSeekChat(client=Client(script), thinking=thinking,
                           context=context)


# ------------------------------------------------------------------ wire shape

def test_tool_specs_are_openai_shaped():
    specs = ds.tool_specs()
    assert len(specs) > 40
    names = []
    for s in specs:
        assert s["type"] == "function"
        fn = s["function"]
        assert set(fn) == {"name", "description", "parameters"}
        assert "." not in fn["name"]
        assert fn["parameters"]["type"] == "object"
        names.append(fn["name"])
    assert len(names) == len(set(names)), "tool names must be unique"


def test_a_union_type_becomes_anyof():
    out = ds._schema({"type": ["integer", "string"], "description": "slot"})
    assert "type" not in out
    assert out["anyOf"] == [{"type": "integer"}, {"type": "string"}]
    assert out["description"] == "slot"


# --------------------------------------------------------------------- the loop

def test_a_tool_call_is_executed_and_fed_back(monkeypatch):
    ran = []

    def fake_execute(name, args):
        ran.append((name, args))
        return '{"name": "Sakura"}', True, '{"name": "Sakura"}'

    monkeypatch.setattr(ds, "execute_tool", fake_execute)
    script = [
        Response(Message(tool_calls=[ToolCall("t1", "pattern_get",
                                              '{"slot": 0}')]),
                 "tool_calls"),
        Response(Message(content="that pattern is called Sakura")),
    ]
    c = make_chat(script, context=lambda: "pattern 1-01")
    events = []
    reply = c.send("what is in slot 0?", emit=events.append)

    assert "Sakura" in reply
    assert ran == [("pattern_get", {"slot": 0})]
    kinds = [e["type"] for e in events]
    assert kinds[:3] == ["thinking", "tool", "result"]
    assert "text" in kinds and kinds[-1] == "done"

    second = c.client.chat.completions.calls[1]["messages"]
    roles = [m["role"] for m in second]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second[0]["content"].startswith(ds.SYSTEM[:20])
    assert "pattern 1-01" in second[0]["content"]
    assert second[2]["tool_calls"][0]["function"]["name"] == "pattern_get"
    assert second[3] == {"role": "tool", "tool_call_id": "t1",
                         "content": '{"name": "Sakura"}'}


def test_parallel_calls_each_get_a_tool_result(monkeypatch):
    monkeypatch.setattr(ds, "execute_tool",
                        lambda name, args: ("{}", True, "{}"))
    script = [
        Response(Message(tool_calls=[
            ToolCall("a", "pattern_get", '{"slot": 0}'),
            ToolCall("b", "device_info", "{}"),
        ]), "tool_calls"),
        Response(Message(content="both read")),
    ]
    c = make_chat(script)
    c.send("read two things", emit=lambda e: None)
    msgs = c.client.chat.completions.calls[1]["messages"]
    tools = [m for m in msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools] == ["a", "b"]


def test_invalid_arguments_are_reported_not_crashed(monkeypatch):
    called = []
    monkeypatch.setattr(ds, "execute_tool",
                        lambda name, args: called.append(name) or ("{}", True, "{}"))
    script = [
        Response(Message(tool_calls=[ToolCall("t1", "pattern_get", "not json")]),
                 "tool_calls"),
        Response(Message(content="sorry")),
    ]
    c = make_chat(script)
    events = []
    c.send("go", emit=events.append)
    assert called == [], "invalid JSON must not reach the tool"
    result = next(e for e in events if e["type"] == "result")
    assert result["ok"] is False
    tool_msg = [m for m in c.client.chat.completions.calls[1]["messages"]
                if m["role"] == "tool"][0]
    assert "invalid tool arguments" in tool_msg["content"]


def test_thinking_reasoning_is_echoed_back(monkeypatch):
    monkeypatch.setattr(ds, "execute_tool", lambda n, a: ("{}", True, "{}"))
    script = [
        Response(Message(tool_calls=[ToolCall("t1", "device_info")],
                         reasoning_content="I should read the device."),
                 "tool_calls"),
        Response(Message(content="ok", reasoning_content="Now I can answer.")),
    ]
    c = make_chat(script, thinking=True)
    c.send("go", emit=lambda e: None)
    second = c.client.chat.completions.calls[1]["messages"]
    assistant = [m for m in second if m["role"] == "assistant"][0]
    assert assistant["reasoning_content"] == "I should read the device."
    # non-thinking disables it on the wire instead
    kw = c.client.chat.completions.calls[0]
    assert kw.get("reasoning_effort") == "high"
    assert "extra_body" not in kw


def test_non_thinking_sets_the_switch(monkeypatch):
    monkeypatch.setattr(ds, "execute_tool", lambda n, a: ("{}", True, "{}"))
    c = make_chat([Response(Message(content="hi"))])
    c.send("go", emit=lambda e: None)
    kw = c.client.chat.completions.calls[0]
    assert kw["extra_body"] == {"thinking": {"type": "disabled"}}
    assert kw["tools"] and kw["tool_choice"] == "auto"


def test_api_failure_surfaces_rather_than_raising():
    class Boom:
        def __init__(self):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=lambda **kw: (_ for _ in ()).throw(
                        RuntimeError("connection reset"))))
    c = ds.DeepSeekChat(client=Boom())
    events = []
    reply = c.send("hello", emit=events.append)
    assert "connection reset" in reply
    assert any(e["type"] == "error" for e in events)
    assert c.busy is False


def test_reset_and_model_validation():
    c = make_chat([Response(Message(content="one"))])
    c.send("first", emit=lambda e: None)
    assert c.messages
    c.reset()
    assert c.messages == []
    c.set_model("deepseek-v4-pro")
    assert c.model == "deepseek-v4-pro"
    c.set_model("not-a-model")
    assert c.model == "deepseek-v4-pro"


# ----------------------------------------------------------------- credentials

def test_key_is_saved_hidden_and_read_back(tmp_path, monkeypatch):
    from tr8s import config
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    key = "sk-" + "a" * 40
    ds.save_key(key)
    assert ds.saved_key() == key
    assert ds.api_key() == key
    assert (tmp_path / "studio.json").stat().st_mode & 0o777 == 0o600
    ds.save_key("")
    assert ds.saved_key() is None


def test_a_malformed_key_is_refused(tmp_path, monkeypatch):
    from tr8s import config
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    with pytest.raises(ValueError):
        ds.save_key("short")
    with pytest.raises(ValueError):
        ds.save_key("sk-" + "a" * 30 + " with spaces")


def test_test_key_reports_a_real_completion(monkeypatch):
    class C:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    return types.SimpleNamespace(model="deepseek-flash")
    monkeypatch.setattr(ds, "_client", lambda *a, **k: C())
    out = ds.test_key("sk-" + "a" * 40)
    assert out["ok"] is True
    assert out["model"] == "deepseek-flash"
    assert isinstance(out["ms"], int)


def test_status_shape_without_a_chat(monkeypatch, tmp_path):
    from tr8s import config
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    st = ds.status(None)
    assert st["provider"] == "deepseek"
    assert st["model"] == "deepseek-flash"
    assert st["models"] == ["deepseek-flash", "deepseek-v4-pro"]
    assert st["has_key"] is False


# ------------------------------------------------------- history repair

def _call(cid="a"):
    return {"id": cid, "type": "function",
            "function": {"name": "styles_list", "arguments": "{}"}}


def test_history_repair_inserts_a_missing_tool_result():
    msgs = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "", "tool_calls": [_call()]},
        {"role": "user", "content": "two"},
        {"role": "tool", "tool_call_id": "a", "content": "late result"},
    ]
    out, changed = ds._repair_tool_history(msgs)
    assert changed
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "user"]
    assert out[2]["tool_call_id"] == "a"
    assert "missing" in out[2]["content"]


def test_history_repair_leaves_a_good_conversation_alone():
    msgs = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "", "tool_calls": [_call()]},
        {"role": "tool", "tool_call_id": "a", "content": "{}"},
        {"role": "assistant", "content": "done"},
    ]
    out, changed = ds._repair_tool_history(msgs)
    assert changed is False
    assert out == msgs


def test_history_repair_drops_orphan_and_duplicate_results():
    msgs = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "", "tool_calls": [_call()]},
        {"role": "tool", "tool_call_id": "a", "content": "{}"},
        {"role": "tool", "tool_call_id": "a", "content": "twice"},
        {"role": "tool", "tool_call_id": "zzz", "content": "orphan"},
    ]
    out, changed = ds._repair_tool_history(msgs)
    assert changed
    assert [m["role"] for m in out] == ["user", "assistant", "tool"]
    assert out[-1]["tool_call_id"] == "a"


def test_a_malformed_history_is_repaired_before_the_request(monkeypatch):
    monkeypatch.setattr(ds, "execute_tool", lambda n, a: ("{}", True, "{}"))
    c = make_chat([Response(Message(content="ok"))])
    c.messages = [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "", "tool_calls": [_call()]},
    ]
    c.send("now", emit=lambda e: None)
    sent = c.client.chat.completions.calls[0]["messages"]
    assert [m["role"] for m in sent] == \
        ["system", "user", "assistant", "tool", "user"]
    assert sent[3]["tool_call_id"] == "a"

