from pathlib import Path
import tempfile
import unittest

from serve.frontend import ChatTemplate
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
