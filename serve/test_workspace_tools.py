import json
import threading
import unittest
from unittest.mock import patch

from serve.mcp import McpError
from serve.workspace_tools import ChatTools, Results, capabilities, exa_results, read_result


class ChatAccessTests(unittest.TestCase):
    def names(self, scope):
        return {t["name"] for t in scope.template_tools()}

    def test_scopes_are_independent_and_off_by_default(self):
        cfg = {"ssh_profiles": ["my-rig"]}
        for internet in (True, False):
            for ssh in ("", "my-rig"):
                scope = ChatTools({"internet": internet, "ssh": ssh}, cfg)
                self.assertEqual(self.names(scope), ({"search_web", "read_web_result", "get_current_weather"} if internet else set()) |
                                 ({"ssh_diagnostics"} if ssh else set()))
        with patch("serve.workspace_tools.search_web") as outbound, patch("serve.workspace_tools.ssh_report") as report:
            scope = ChatTools({}, cfg)
            for name in ("search_web", "ssh_diagnostics"):
                self.assertFalse(scope.call(name, {})["ok"])
            outbound.assert_not_called()
            report.assert_not_called()

    def test_operator_policy_and_tool_results_are_bound_to_each_request(self):
        cfg = {"internet": False, "ssh_profiles": ["rig", "-invalid", "rig"]}
        self.assertEqual(capabilities(cfg), {"internet": False, "ssh_profiles": ["rig"]})
        for choice in ({"internet": True}, {"internet": "false"}, {"ssh": "other"}, {"unknown": True}):
            with self.assertRaises(ValueError):
                ChatTools(choice, cfg)
        first, second = ChatTools({"internet": True}), ChatTools({"internet": True})
        hits = [{"title": "Python", "url": "https://www.python.org/", "snippet": "Official site"}]
        with patch("serve.workspace_tools.search_web", return_value=("DuckDuckGo Search", hits)), patch("serve.workspace_tools.read_result", return_value={"text":"Python"}) as read:
            self.assertTrue(first.call("search_web", {"query":"Python"})["ok"])
            self.assertFalse(second.call("read_web_result", {"result":1})["ok"])
            self.assertTrue(first.call("read_web_result", {"result":1})["ok"])
            read.assert_called_once_with(hits[0]["url"])
        event = threading.Event()
        event.set()
        with patch("serve.workspace_tools.search_web") as search:
            self.assertFalse(first.call("search_web", {"query":"x"}, event)["ok"])
            search.assert_not_called()

    def test_search_provider_priority_and_independent_fallback(self):
        scope = ChatTools({"internet": True})
        hits = [{"title": "Library reference", "url": "https://docs.python.org/", "snippet": "Reference"}]
        args = {"query": "python library reference"}
        with patch("serve.workspace_tools.duckduckgo_search", return_value=hits), \
             patch("serve.workspace_tools.exa_search") as alternate:
            result = scope.call("search_web", args)
            self.assertEqual(json.loads(result["text"])["provider"], "DuckDuckGo Search")
            alternate.assert_not_called()
        for failure in ([], ValueError("browser check"), TimeoutError("timed out")):
            with self.subTest(failure=str(failure)), patch("serve.workspace_tools.duckduckgo_search") as first, \
                 patch("serve.workspace_tools.exa_search", return_value=hits) as alternate, \
                 patch("serve.workspace_tools.instant_answer") as topics:
                if isinstance(failure, list):
                    first.return_value = failure
                else:
                    first.side_effect = failure
                result = scope.call("search_web", args)
                self.assertTrue(result["ok"], result["text"])
                self.assertEqual(json.loads(result["text"]), {"provider": "Exa", "results": [dict(result=1, **hits[0])]})
                self.assertEqual(alternate.call_args.args[0], args["query"])
                topics.assert_not_called()
        with patch("serve.workspace_tools.duckduckgo_search", side_effect=ValueError("browser check")), \
             patch("serve.workspace_tools.exa_search", side_effect=McpError("HTTP 429")), \
             patch("serve.workspace_tools.instant_answer", return_value=hits) as topics:
            result = scope.call("search_web", args)
            self.assertEqual(json.loads(result["text"])["provider"], "DuckDuckGo Instant Answer")
            topics.return_value = []
            result = scope.call("search_web", args)
            self.assertFalse(result["ok"])
            self.assertIn("Exa: HTTP 429", result["text"])
            self.assertFalse(scope.call("read_web_result", {"result": 1})["ok"])

    def test_exa_parse_and_cancellation(self):
        block = {"type": "text", "text": "Title: First\nURL: https://example.org/a\nPublished: N/A\nHighlights:\nUseful text\n\n---\n\n"
                 "Title: Duplicate\nURL: https://example.org/a\nHighlights:\nDuplicate\n\n---\n\n"
                 "Title: Invalid link\nURL: file:///somewhere\nHighlights:\nNot a source\n\n---\n\n"
                 "Title: Second\nAuthor: Ada\nURL: https://example.net/b\nText: More\ninformation"}
        self.assertEqual(exa_results([block]), [
            {"title": "First", "url": "https://example.org/a", "snippet": "Useful text"},
            {"title": "Second", "url": "https://example.net/b", "snippet": "More information"}])
        stop = threading.Event()
        def cancel_search(query):
            stop.set()
            return []
        with patch("serve.workspace_tools.duckduckgo_search", side_effect=cancel_search), \
             patch("serve.workspace_tools.exa_search") as alternate:
            self.assertFalse(ChatTools({"internet": True}).call("search_web", {"query": "museum"}, stop)["ok"])
            alternate.assert_not_called()

    def test_read_public_json_as_text(self):
        from email.message import Message
        from io import BytesIO
        response = BytesIO(b'{"name":"C++   <chrono>"}')
        response.status = 200
        response.headers = Message()
        response.headers["Content-Type"] = "application/json; charset=utf-8"
        with patch("serve.workspace_tools.socket.getaddrinfo", return_value=[(None, None, None, None, ("1.1.1.1", 443))]), \
             patch("serve.workspace_tools.http.client.HTTPSConnection") as https:
            https.return_value.getresponse.return_value = response
            result = read_result("https://example.org/data.json")
            self.assertEqual(json.loads(result["text"])["name"], "C++   <chrono>")

    def test_current_weather_requires_permission_and_recent_data(self):
        off, on = ChatTools({}), ChatTools({"internet": True})
        geo = {"results": [{"name": "London", "latitude": 51.5, "longitude": -0.12, "country_code": "GB"}]}
        current = {"current": {"time": 100000, "temperature_2m": 0.0, "wind_speed_10m": 2.5},
                   "current_units": {"temperature_2m": "°C", "wind_speed_10m": "m/s"}, "timezone": "GMT", "utc_offset_seconds": 0}
        args = {"city": "London", "country_code": "gb"}
        with patch("serve.workspace_tools.weather_json", side_effect=[geo, current]) as get, patch("serve.workspace_tools.time.time", return_value=100001):
            self.assertFalse(off.call("get_current_weather", args)["ok"])
            self.assertFalse(on.call("get_current_weather", dict(args, url="https://example.net"))["ok"])
            get.assert_not_called()
            result = on.call("get_current_weather", args)
            self.assertTrue(result["ok"], result["text"])
            data = json.loads(result["text"])
            self.assertEqual((data["country"], data["current"]["temperature_2m"]), ("GB", 0.0))
            self.assertIn("countryCode=GB", get.call_args_list[0].args[0])
            self.assertEqual(data["url"], get.call_args_list[1].args[0])
        with patch("serve.workspace_tools.weather_json", side_effect=[geo, current]), patch("serve.workspace_tools.time.time", return_value=120000):
            self.assertFalse(on.call("get_current_weather", args)["ok"])
        with patch("serve.workspace_tools.weather_json", return_value={}):
            self.assertFalse(on.call("get_current_weather", args)["ok"])

    def test_only_links_in_the_current_user_message_can_be_opened(self):
        old = {"role": "user", "content": "https://example.net/"}
        recent = {"role": "user", "content": [{"type": "text", "text": "Read [Python](https://en.wikipedia.org/wiki/Python_(programming_language))."}]}
        url = "https://en.wikipedia.org/wiki/Python_(programming_language)"
        on = ChatTools({"internet": True}, messages=[old, recent])
        off = ChatTools({}, messages=[recent])
        self.assertIn("read_user_link", self.names(on))
        self.assertNotIn("read_user_link", self.names(off))
        self.assertNotIn("read_user_link", self.names(ChatTools({"internet": True}, messages=[old, {"role":"tool","content":url}])))
        with patch("serve.workspace_tools.read_result", return_value={"text": "Python"}) as read:
            self.assertFalse(on.call("read_user_link", {"url": old["content"]})["ok"])
            self.assertFalse(off.call("read_user_link", {"url": url})["ok"])
            self.assertTrue(on.call("read_user_link", {"url": url})["ok"])
            read.assert_called_once_with(url)

    def test_temporary_internet_permission_expires_for_new_requests(self):
        cfg = {"internet": True, "internet_until": 1500}
        with patch("serve.workspace_tools.time.time", return_value=1499):
            self.assertTrue(capabilities(cfg)["internet"])
        with patch("serve.workspace_tools.time.time", return_value=1500):
            with self.assertRaises(ValueError):
                ChatTools({"internet": True}, cfg)

    def test_only_selected_ssh_profile_and_fixed_reports(self):
        scope = ChatTools({"ssh":"rig"}, {"ssh_profiles":["rig","second"]})
        with patch("serve.workspace_tools.subprocess.Popen") as popen:
            self.assertFalse(scope.call("ssh_diagnostics", {"report":"unsupported"})["ok"])
            popen.assert_not_called()
        with patch("serve.workspace_tools.ssh_report", return_value={"output":"example"}) as report:
            self.assertFalse(scope.call("ssh_diagnostics", {"report":"cpu", "host":"second"})["ok"])
            self.assertTrue(scope.call("ssh_diagnostics", {"report":"cpu"})["ok"])
            self.assertEqual(report.call_args.args[:2], ("rig","cpu"))

    def test_parse_normal_results_and_reject_private_pages(self):
        parser = Results()
        parser.feed('<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python.org%2F">Python <b>site</b></a>'
                    '<a class="result__snippet">An <strong>example</strong>.</a>')
        self.assertEqual(parser.items, [{"title":"Python site","url":"https://www.python.org/","snippet":"An example."}])
        with self.assertRaises(ValueError):
            read_result("https://127.0.0.1/")
        with self.assertRaises(ValueError):
            read_result("file:///example")
        with self.assertRaises(ValueError):
            read_result("https://user:pass@example.org/")

    def test_web_conversation_cache_id_is_stable_and_distinct(self):
        from serve.server import _conversation_sid
        a, b = {"dacan_chat_id":"a" * 32}, {"dacan_chat_id":"b" * 32}
        self.assertNotEqual(_conversation_sid(a), 0)
        self.assertEqual(_conversation_sid(a), _conversation_sid(dict(a)))
        self.assertNotEqual(_conversation_sid(a), _conversation_sid(b))
        self.assertEqual(_conversation_sid({"dacan_chat_id":"invalid"}), 0)
