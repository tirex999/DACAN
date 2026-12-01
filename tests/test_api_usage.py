"""Shared API rates reprice completed server totals without reloading the engine."""
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from urllib.request import Request, urlopen

from serve import runconfig
from serve.server import Service, api_usage_view, host_names_for, make_handler


class ApiUsageTests(unittest.TestCase):
    def test_partial_and_full_cache_with_fractional_rates(self):
        rates = runconfig.api_rates({"uncached_input_usd_per_million": 3, "output_usd_per_million": 0.125})
        totals = {"since": 42, "prompt_tokens": 2_500_000, "reused": 1_500_000, "output_tokens": 500_000}
        usage = api_usage_view(totals, rates, False)
        self.assertEqual((usage["since"], usage["cached_input_tokens"], usage["uncached_input_tokens"],
                          usage["output_tokens"], usage["estimated_usd"]), (42, 1_500_000, 1_000_000, 500_000, 3.0625))
        totals.update(reused=2_500_000, output_tokens=1)
        self.assertEqual(api_usage_view(totals, rates, False)["estimated_usd"], 0.125 / 1_000_000)
        self.assertEqual(api_usage_view(totals, runconfig.api_rates({}), False)["estimated_usd"], 0)

    def test_reject_invalid_rates_before_any_change(self):
        for rate in (-1, float("nan"), float("inf"), True, "3", 10 ** 400):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                runconfig.apply({}, {"uncached_input_usd_per_million": 3, "output_usd_per_million": rate})

    def test_shared_rate_edit_is_durable_and_reprices_the_same_totals(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            path.write_text('{"model":"test","args":[]}', encoding="utf-8")
            tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [])
            service = Service(SimpleNamespace(alive=lambda: True), tokenizer, None, "test-model")
            service.config_path = str(path)
            service.host_names = host_names_for("127.0.0.1", service.allowed_hosts, service.trusted_origins)
            service.totals.update(prompt_tokens=3_000_000, reused=2_000_000, output_tokens=1_000_000)
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{httpd.server_port}"
            def save(changes):
                req = Request(base + "/config", data=json.dumps({"set": changes}).encode(),
                              headers={"Content-Type": "application/json", "Origin": base})
                with urlopen(req, timeout=5) as response:
                    return json.load(response)
            def usage():
                with urlopen(base + "/metrics", timeout=5) as response:
                    return json.load(response)["api_usage"]
            try:
                initial = usage()
                self.assertEqual(initial["estimated_usd"], 0)
                changes = {"uncached_input_usd_per_million": 3, "output_usd_per_million": 10}
                saved = save(changes)
                self.assertEqual(set(saved["changed"]), set(changes))
                self.assertNotIn("engine", saved)
                current = usage()
                self.assertEqual((current["since"], current["estimated_usd"]), (initial["since"], 13))
                self.assertEqual(runconfig.api_rates(runconfig.load(path)), changes)
                save({"output_usd_per_million": 0})
                self.assertEqual(usage()["estimated_usd"], 3)
                save({"uncached_input_usd_per_million": None})
                self.assertEqual(usage()["estimated_usd"], 0)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join()
