"""Check both DACAN pages and their offline assets through the production web handler."""
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
import re
import threading
from types import SimpleNamespace
import unittest
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen

from serve.server import Service, host_names_for, make_handler


class PageAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = []
        self.ids = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag in ("script", "img") and "src" in attrs:
            self.files.append(attrs["src"])
        if tag == "link" and attrs.get("rel") in ("stylesheet", "icon"):
            self.files.append(attrs["href"])


class WebWorkspaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [])
        service = Service(SimpleNamespace(), tokenizer, None, "test-model")
        service.api_monitor = True
        service.host_names = host_names_for("127.0.0.1", service.allowed_hosts, service.trusted_origins)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_pages_resolve_their_local_assets(self):
        types = {".woff2": "font/woff2", ".webp": "image/webp", ".svg": "image/svg+xml",
                 ".js": "text/javascript", ".css": "text/css"}
        for path in ("/", "/api-monitor"):
            with self.subTest(page=path):
                page_url = self.base + path
                page = PageAssets()
                with urlopen(page_url, timeout=5) as response:
                    page.feed(response.read().decode("utf-8"))
                self.assertEqual(len(page.ids), len(set(page.ids)))
                pending = {urljoin(page_url, f) for f in page.files}
                visited = set()
                while pending:
                    url = pending.pop()
                    if url in visited:
                        continue
                    visited.add(url)
                    self.assertEqual(urlsplit(url).netloc, urlsplit(page_url).netloc)
                    extension = "." + urlsplit(url).path.rsplit(".", 1)[-1]
                    with urlopen(url, timeout=5) as resource:
                        self.assertEqual(resource.headers.get_content_type(), types[extension])
                        data = resource.read()
                    self.assertTrue(data)
                    if extension == ".css":
                        for asset in re.findall(r'url\(["\x27]?([^)"\x27]+)["\x27]?\)', data.decode("utf-8")):
                            pending.add(urljoin(url, asset))
                self.assertTrue(any(urlsplit(u).path.endswith(".woff2") for u in visited))
                if path == "/":
                    self.assertTrue(any(urlsplit(u).path.endswith(".webp") for u in visited))
