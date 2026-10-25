"""serve/test_minimax_format.py - DACAN (25.10.2026): the MiniMax-M3 format (frontend.MiniMaxOutputParser,
parse_minimax_calls, model_format): reasoning and its absence, content, tool calls with nested arguments (as the
template's to_xml writes them), several calls in a block, a block cut off by the end of the turn - fed whole and one
character at a time, which must give the same text and calls."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from serve.frontend import (MINIMAX_M3_FORMAT, QWEN_FORMAT, MiniMaxOutputParser, OutputParser,  # noqa: E402
                            model_format)

NS = "]<]minimax[>["
TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"},
    "options": {"type": "object", "properties": {"overwrite": {"type": "boolean"}, "tags": {"type": "array",
                                                                                           "items": {"type": "string"}}}}}}},
         {"name": "search", "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                                                                           "limit": {"type": "integer"}}}}]


def run(text, chunk=None):
    p = MiniMaxOutputParser(thinking=True, tools=TOOLS)
    events = []
    if chunk is None:
        events += p.feed(text)
    else:
        for i in range(0, len(text), chunk):
            events += p.feed(text[i:i + chunk])
    events += p.finish("stop")
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
    return reasoning, content, calls


class MiniMaxFormat(unittest.TestCase):
    def check(self, text, reasoning, content, calls):
        for chunk in (None, 1, 3, 7):
            with self.subTest(chunk=chunk):
                self.assertEqual(run(text, chunk), (reasoning, content, calls))

    def test_reasoning_then_answer(self):
        self.check("<mm:think>The user asks for the capital.\nFrance -> Paris.</mm:think>\n\nParis",
                   "The user asks for the capital.\nFrance -> Paris.", "Paris", [])

    def test_no_reasoning(self):
        self.check("</mm:think>Paris", "", "Paris", [])

    def test_plain_text_without_tags(self):
        self.check("Paris is the capital.", "", "Paris is the capital.", [])

    def test_tool_call_nested(self):
        text = ("<mm:think>Write it.</mm:think>I will write the file.\n" + NS + "<tool_call>\n"
                + NS + '<invoke name="write_file">' + NS + "<path>/tmp/a.txt" + NS + "</path>"
                + NS + "<content>line 1\nline <2> & 3" + NS + "</content>" + NS + "<mode>644" + NS + "</mode>"
                + NS + "<options>" + NS + "<overwrite>true" + NS + "</overwrite>" + NS + "<tags>"
                + NS + "<item>a" + NS + "</item>" + NS + "<item>b" + NS + "</item>" + NS + "</tags>" + NS + "</options>"
                + NS + "</invoke>\n" + NS + "</tool_call>")
        self.check(text, "Write it.", "I will write the file.\n",
                   [("write_file", {"path": "/tmp/a.txt", "content": "line 1\nline <2> & 3", "mode": 644,
                                    "options": {"overwrite": True, "tags": ["a", "b"]}})])

    def test_two_calls_one_block(self):
        text = ("</mm:think>" + NS + "<tool_call>\n" + NS + '<invoke name="search">' + NS + "<query>dacan" + NS
                + "</query>" + NS + "<limit>5" + NS + "</limit>" + NS + "</invoke>\n" + NS + '<invoke name="search">'
                + NS + "<query>123" + NS + "</query>" + NS + "</invoke>\n" + NS + "</tool_call>")
        self.check(text, "", "", [("search", {"query": "dacan", "limit": 5}), ("search", {"query": "123"})])

    def test_cut_inside_call_is_text(self):
        text = "</mm:think>ok " + NS + "<tool_call>\n" + NS + '<invoke name="search">' + NS + "<query>x"
        self.check(text, "", "ok " + NS + "<tool_call>\n" + NS + '<invoke name="search">' + NS + "<query>x", [])

    def test_unterminated_reasoning(self):
        self.check("<mm:think>still thinking", "still thinking", "", [])

    def test_format_selection(self):
        self.assertIs(model_format("{%- set ns_token = ']<]minimax[>[' -%}"), MINIMAX_M3_FORMAT)
        self.assertIs(model_format("{% for message in messages %}<|im_start|>{% endfor %}"), QWEN_FORMAT)
        self.assertIs(QWEN_FORMAT.parser, OutputParser)
        self.assertEqual(QWEN_FORMAT.end_tokens, ("<|im_end|>", "<|endoftext|>"))


if __name__ == "__main__":
    unittest.main()
