from pathlib import Path
import tempfile
import unittest

from serve.frontend import ChatTemplate, OutputParser
from tools.dacan_tokenizer import Tokenizer


class Qwen4FrontendTest(unittest.TestCase):
    def test_complete_token_precedes_merging_only_for_qwen4(self):
        vocab = ["a", "b", "c", "abc", "ab"]
        normal = [1] * len(vocab)
        self.assertEqual(Tokenizer(vocab, ["a b"], normal, "qwen4").encode("abc"), [3])
        self.assertEqual(Tokenizer(vocab, ["a b"], normal, "qwen35").encode("abc"), [4, 2])

    def test_unmatched_word_still_uses_normal_bpe(self):
        vocab = ["a", "b", "c", "ab"]
        tok = Tokenizer(vocab, ["a b"], [1] * len(vocab), "qwen4")
        self.assertEqual(tok.encode("abc"), [3, 2])

    def test_generation_span_renders_body_with_whitespace_control(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "chat_template.jinja"
            path.write_text("before {%- generation -%} {{ messages[0].content }} {%- endgeneration -%} after")
            self.assertEqual(ChatTemplate(path).render([{"role": "user", "content": "body"}]), "beforebodyafter")


class SoupToolCall(unittest.TestCase):
    """13.12.2026: the Swift quant writes calls as its own soup — `<tool_call>​read_file><tool_call><path>...`.
    With recover a whole such call becomes a tool_call, with or without its closing `</tool_call>`."""

    SOUP = ("<tool_call>​read_file><tool_call><path><tool_call>/etc/hostname><tool_call>"
            "</path><tool_call></read_file>")
    TOOLS = [{"name": "read_file", "parameters": {"properties": {"path": {"type": "string"}}}}, {"name": "todo", "parameters": {"properties": {"merge": {"type": "boolean"}, "todos": {"type": "array"}}}}]

    def events(self, text, reason=None):
        p = OutputParser(thinking=False, tools=self.TOOLS, stream_tools=True, recover=True)
        return p.feed(text) + p.finish(reason)

    def test_without_the_closing_tag(self):
        evs = self.events("fragment " + self.SOUP)
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1, [e.kind for e in evs])
        self.assertEqual(calls[0].call.name, "read_file")
        self.assertEqual(calls[0].call.arguments, {"path": "/etc/hostname"})

    def test_with_the_closing_tag(self):
        evs = self.events(self.SOUP + "\n</tool_call>")
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.arguments, {"path": "/etc/hostname"})

    def test_xml_function_parameter_form(self):
        """19:50 Тирекс: `<function name="todo">` с `<parameter=merge>` — без кавычек у ключа."""
        body = """<tool_call>
<function name="todo">
<parameter=merge>
true
</parameter>
<parameter=todos>
[{"id": "m7"}]
</parameter>
</function>
</tool_call>"""
        evs = self.events(body)
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1, [e.kind for e in evs])
        self.assertEqual(calls[0].call.name, "todo")
        self.assertEqual(calls[0].call.arguments["merge"], True)
        self.assertEqual(calls[0].call.arguments["todos"], [{"id": "m7"}])

    def test_xml_invoke_named_parameter_form(self):
        """19:51 Тирекс: `<invoke name="todo"><parameter name="todos">` с рваными закрывашками."""
        body = """<function_calls><invoke name="todo"><parameter name="todos">[{"id": "m8"}]
</parameter></invoke></invoke></function_calls>"""
        evs = self.events(body)
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1, [e.kind for e in evs])
        self.assertEqual(calls[0].call.arguments, {"todos": [{"id": "m8"}]})

    def test_recover_off_keeps_it_text(self):
        p = OutputParser(thinking=False, tools=self.TOOLS, stream_tools=True, recover=False)
        evs = p.feed(self.SOUP) + p.finish()
        self.assertFalse([e for e in evs if e.kind == "tool_call"])

    def test_equals_json_form(self):
        """The vision loop form: `<tool_call>browser_vision={"question":"…"}</browser_vision>`."""
        p = OutputParser(thinking=False, tools=self.TOOLS + [{"name": "browser_vision", "parameters": {}}],
                         stream_tools=True, recover=True)
        evs = p.feed('<tool_call>browser_vision={"question":"hi there"}</browser_vision>') + p.finish()
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1, [e.kind for e in evs])
        self.assertEqual(calls[0].call.name, "browser_vision")
        self.assertEqual(calls[0].call.arguments, {"question": "hi there"})

    def test_inline_child_form(self):
        """`<tool_call>terminal<command>date</command></terminal>`."""
        p = OutputParser(thinking=False, tools=self.TOOLS + [{"name": "terminal", "parameters": {}}],
                         stream_tools=True, recover=True)
        evs = p.feed("<tool_call>terminal<command>date</command></terminal>") + p.finish()
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1, [e.kind for e in evs])
        self.assertEqual(calls[0].call.name, "terminal")
        self.assertEqual(calls[0].call.arguments, {"command": "date"})

    def test_pythonish_form_with_number(self):
        """`<tool_call>17=browser_vision({"question": "…"});<|end|>` seen live on 13.12."""
        p = OutputParser(thinking=False, tools=self.TOOLS + [{"name": "browser_vision", "parameters": {}}],
                         stream_tools=True, recover=True)
        evs = p.feed('<tool_call>17=browser_vision({"question": "Что на экране?"});<|end|>') + p.finish()
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1, [e.kind for e in evs])
        self.assertEqual(calls[0].call.arguments, {"question": "Что на экране?"})

    def test_numbered_gt_dup_form(self):
        """The live 10:52 sample: `<tool_call>11=browser_vision>browser_vision({"question": "…"})`."""
        p = OutputParser(thinking=False, tools=self.TOOLS + [{"name": "browser_vision", "parameters": {}}],
                         stream_tools=True, recover=True)
        txt = '<tool_call>11=browser_vision>browser_vision({"question": "Что на экране?"})</browser_vision>'
        evs = p.feed(txt) + p.finish()
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1, [e.kind for e in evs])
        self.assertEqual(calls[0].call.arguments, {"question": "Что на экране?"})
