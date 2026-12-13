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
    TOOLS = [{"name": "read_file", "parameters": {"properties": {"path": {"type": "string"}}}}]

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

    def test_recover_off_keeps_it_text(self):
        p = OutputParser(thinking=False, tools=self.TOOLS, stream_tools=True, recover=False)
        evs = p.feed(self.SOUP) + p.finish()
        self.assertFalse([e for e in evs if e.kind == "tool_call"])
