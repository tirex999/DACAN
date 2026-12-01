"""Opt-in network tools for the built-in chat. One scope and one result list per request."""
import http.client
import ipaddress
import json
import re
import socket
import ssl
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from serve.mcp import PROTOCOL, HttpTransport, McpCancelled, McpError

DDG = "https://html.duckduckgo.com/html/"
SSH_COMMANDS = {
    "system": "uname -srm",
    "cpu": "LC_ALL=C lscpu",
    "memory": "LC_ALL=C free -h",
    "gpu": "nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv",
}
ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}\Z")
MAX_BODY = 768 * 1024


def capabilities(config):
    cfg = config if isinstance(config, dict) else {}
    names = cfg.get("ssh_profiles", [])
    internet = cfg.get("internet", True) is True
    if "internet_until" in cfg:
        until = cfg["internet_until"]
        internet = internet and type(until) in (int, float) and time.time() < until
    return {"internet": internet,
            "ssh_profiles": list(dict.fromkeys(x for x in names if isinstance(x, str) and ALIAS.fullmatch(x)))
            if isinstance(names, list) else []}


def public_link(url):
    try:
        p = urlsplit(url)
        return bool(p.scheme in ("https", "http") and p.hostname and not p.username and not p.password
                    and p.port in (None, 80, 443) and not any(ord(c) < 33 for c in url))
    except ValueError:
        return False


def links_in_user_message(messages):
    """Offer links from the current user turn. Ignore model replies, tool output and older turns."""
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        return []
    last = messages[-1]
    if last.get("role") != "user":
        return []
    content = last.get("content", "")
    if isinstance(content, list):
        content = " ".join(part["text"] for part in content if isinstance(part, dict)
                           and part.get("type") == "text" and isinstance(part.get("text"), str))
    if not isinstance(content, str):
        return []
    links = []
    for match in re.finditer(r"""https://[^\s<>"'\x60]+""", content, re.I):
        url = match.group().rstrip(".,;:!?»")
        for opening, closing in (("(", ")"), ("[", "]")):
            while url.endswith(closing) and url.count(closing) > url.count(opening):
                url = url[:-1]
        if len(url) <= 2048 and public_link(url) and url not in links:
            links.append(url)
            if len(links) == 8:
                break
    return links


class Results(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
        self.field = None
        self.end = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        cls = (values.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            self.field = None
            href = urljoin(DDG, values.get("href") or "")
            p = urlsplit(href)
            if p.hostname in ("duckduckgo.com", "www.duckduckgo.com", "html.duckduckgo.com") and p.path.startswith("/l/"):
                href = parse_qs(p.query).get("uddg", [""])[0]
            if public_link(href) and len(self.items) < 6:
                self.items.append({"url": href, "title": "", "snippet": ""})
                self.field, self.end = "title", tag
        elif self.items and "result__snippet" in cls and not self.items[-1]["snippet"]:
            self.field, self.end = "snippet", tag

    def handle_endtag(self, tag):
        if tag == self.end:
            self.field = self.end = None

    def handle_data(self, data):
        if self.field:
            self.items[-1][self.field] += data


class SearchRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        p = urlsplit(newurl)
        if p.scheme != "https" or p.hostname not in ("duckduckgo.com", "html.duckduckgo.com"):
            raise ValueError("DuckDuckGo did not return a search page.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def instant_answer(query):
    """DuckDuckGo's machine-readable topic index is separate from its general search results."""
    url = "https://api.duckduckgo.com/?" + urlencode({"q": query, "format": "json", "no_html": 1, "skip_disambig": 1})
    with build_opener(SearchRedirects()).open(Request(url, headers={"User-Agent": "DACAN/1.0"}), timeout=7) as r:
        data = json.loads(r.read(MAX_BODY))
    hits = []
    def add(title, link, snippet):
        if isinstance(link, str) and public_link(link) and link not in {h["url"] for h in hits}:
            hits.append({"title":str(title or link)[:220], "url":link, "snippet":str(snippet or "")[:520]})
    add(data.get("Heading"), data.get("AbstractURL"), data.get("AbstractText"))
    for entry in (data.get("Results") or []) + (data.get("RelatedTopics") or []):
        if not isinstance(entry, dict):
            continue
        for item in entry.get("Topics") or [entry]:
            if isinstance(item, dict) and len(hits) < 6:
                title = item.get("Text") or ""
                add(title.split(" - ")[0], item.get("FirstURL"), title)
    return hits


def duckduckgo_search(query):
    url = DDG + "?" + urlencode({"q": query})
    with build_opener(SearchRedirects()).open(Request(url, headers={"User-Agent": "DACAN/1.0", "Accept": "text/html"}), timeout=7) as r:
        html = r.read(MAX_BODY).decode(r.headers.get_content_charset() or "utf-8", "replace")
        if "anomaly-modal" in html or "challenge-form" in html:
            raise ValueError("browser check")
        if r.status != 200:
            raise ValueError(f"HTTP {r.status}")
    page = Results()
    page.feed(html)
    return [{"title": " ".join(x["title"].split())[:220], "url": x["url"], "snippet": " ".join(x["snippet"].split())[:520]}
            for x in page.items if x["title"].strip()]


def exa_results(content):
    """Exa's hosted search returns titled sources with a URL and highlights in MCP text blocks."""
    hits = []
    seen = set()
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text" or not isinstance(block.get("text"), str):
            continue
        sections = re.split(r"\n[ \t]*-{3,}[ \t]*\n\s*(?=Title:)", block["text"].replace("\r\n", "\n"))
        for section in sections:
            parts = re.split(r"\n(?:Highlights|Text|Content|Summary):[ \t]*", section.strip(), maxsplit=1)
            meta = parts[0]
            title = re.search(r"^Title:[ \t]*(.+)$", meta, re.M)
            link = re.search(r"^URL:[ \t]*(\S+)[ \t]*$", meta, re.M)
            if not title or not link or not public_link(link[1]) or link[1] in seen:
                continue
            seen.add(link[1])
            snippet = " ".join(parts[1].split())[:520] if len(parts) == 2 else ""
            hits.append({"title": title[1].strip()[:220], "url": link[1], "snippet": snippet})
            if len(hits) == 6:
                return hits
    return hits


def exa_search(query, cancel=None):
    transport = HttpTransport("Exa", {"url": "https://mcp.exa.ai/mcp?tools=web_search_exa"})
    try:
        hello = transport.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                  "clientInfo": {"name": "DACAN", "version": "1.0"}}, 7, cancel)
        transport.protocol = hello["protocolVersion"]
        transport.notify("notifications/initialized")
        arguments = {"query": query, "numResults": 6,
                     "objective": "Find public sources that directly answer the query. Prefer original sources."}
        result = transport.request("tools/call", {"name": "web_search_exa", "arguments": arguments}, 12, cancel)
        if result.get("isError"):
            raise ValueError("search provider returned an error")
        return exa_results(result.get("content") or [])
    finally:
        transport.close()


def search_web(query, cancel=None):
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 320:
        raise ValueError("Enter a search query of 1–320 characters.")
    query = query.strip()
    failures = []
    for provider, lookup in (("DuckDuckGo Search", duckduckgo_search), ("Exa", lambda q: exa_search(q, cancel)),
                             ("DuckDuckGo Instant Answer", instant_answer)):
        if cancel is not None and cancel.is_set():
            raise ValueError("Search stopped.")
        try:
            hits = lookup(query)
        except McpCancelled:
            raise ValueError("Search stopped.") from None
        except (OSError, ValueError, http.client.HTTPException, McpError, LookupError) as err:
            reason = str(err).splitlines()[0][:64] if str(err) else type(err).__name__
        else:
            if hits:
                return provider, hits
            reason = "no results"
        failures.append(f"{provider}: {reason}")
    raise ValueError("No web results. " + ". ".join(failures))


WEATHER_FIELDS = ("temperature_2m", "apparent_temperature", "relative_humidity_2m",
                  "wind_speed_10m", "precipitation", "weather_code")


class WeatherRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Open-Meteo redirected its API request.")


def weather_json(url):
    request = Request(url, headers={"User-Agent": "DACAN/1.0", "Accept": "application/json"})
    with build_opener(WeatherRedirects()).open(request, timeout=7) as reply:
        raw = reply.read(65537)
    if len(raw) > 65536:
        raise ValueError("Open-Meteo response exceeded the size limit.")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("error"):
        raise ValueError("Open-Meteo did not return weather data.")
    return data


def current_weather(city, country_code=None):
    if not isinstance(city, str) or not 1 <= len(city.strip()) <= 120:
        raise ValueError("Enter a city name of 1–120 characters.")
    query = {"name": city.strip(), "count": 1}
    if country_code is not None:
        if not isinstance(country_code, str) or not re.fullmatch(r"[A-Za-z]{2}", country_code):
            raise ValueError("Use a two-letter country code.")
        query["countryCode"] = country_code.upper()
    places = weather_json("https://geocoding-api.open-meteo.com/v1/search?" + urlencode(query)).get("results")
    if not places:
        raise ValueError("City not found. Use its full name and specify the country if known.")
    place = places[0]
    params = {"latitude": place["latitude"], "longitude": place["longitude"], "current": ",".join(WEATHER_FIELDS),
              "timezone": "auto", "timeformat": "unixtime", "wind_speed_unit": "ms"}
    url = "https://api.open-meteo.com/v1/forecast?" + urlencode(params)
    data = weather_json(url)
    current = data.get("current") or {}
    stamp = current.get("time")
    if type(stamp) not in (int, float) or not -900 <= time.time() - stamp <= 7200:
        raise ValueError("Open-Meteo did not return a recent weather update.")
    if type(current.get("temperature_2m")) not in (int, float):
        raise ValueError("Open-Meteo has no current temperature for this location.")
    zone = timezone(timedelta(seconds=data["utc_offset_seconds"]))
    return {"provider": "Open-Meteo", "url": url, "city": place["name"], "region": place.get("admin1"),
            "country": place.get("country_code"), "local_time": datetime.fromtimestamp(stamp, zone).isoformat(timespec="minutes"),
            "timezone": data["timezone"], "current": {k: current[k] for k in WEATHER_FIELDS if current.get(k) is not None},
            "units": {k: v for k, v in data["current_units"].items() if k in WEATHER_FIELDS}}


class PageText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = 0
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg", "template"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg", "template"):
            self.skip = max(0, self.skip - 1)

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.text.append(data.strip())


def read_result(url):
    """Connect to the exact public address checked before TLS, also on each redirect."""
    for _ in range(4):
        p = urlsplit(url)
        if not public_link(url) or p.scheme != "https" or p.port not in (None, 443):
            raise ValueError("Only public HTTPS result pages can be opened.")
        host = p.hostname.encode("idna").decode("ascii")
        addresses = [a[4][0] for a in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
        if not addresses or any(not ipaddress.ip_address(a).is_global or ipaddress.ip_address(a).is_multicast
                                or any(getattr(ipaddress.ip_address(a), suffix, None) is not None
                                       for suffix in ("ipv4_mapped", "teredo", "sixtofour")) for a in addresses):
            raise ValueError("This result has no public destination.")
        connection = http.client.HTTPSConnection(host, timeout=6, context=ssl.create_default_context())
        # Keep hostname validation and SNI, and prevent a second DNS lookup from selecting another network.
        connection._create_connection = lambda address, timeout, source_address=None: socket.create_connection(
            (addresses[0], address[1]), timeout, source_address)
        try:
            path = p.path or "/"
            connection.request("GET", path + ("?" + p.query if p.query else ""), headers={"User-Agent": "DACAN/1.0"})
            response = connection.getresponse()
            if response.status in (301, 302, 303, 307, 308) and response.getheader("Location"):
                url = urljoin(url, response.getheader("Location"))
                continue
            if response.status != 200:
                raise ValueError(f"The result page returned HTTP {response.status}.")
            kind = response.headers.get_content_type()
            html = kind in ("text/html", "application/xhtml+xml")
            if not (html or kind in ("text/plain", "application/json") or kind.endswith("+json")):
                raise ValueError("This result is not a text page or JSON document.")
            text = response.read(MAX_BODY).decode(response.headers.get_content_charset() or "utf-8", "replace")
            if html:
                page = PageText()
                page.feed(text)
                text = " ".join(page.text)
            if html or kind == "text/plain":
                text = " ".join(text.split())
            return {"url": url, "text": text[:7500]}
        finally:
            connection.close()
    raise ValueError("The page redirected too many times.")


def ssh_report(profile, report, config, cancel):
    if not isinstance(report, str) or report not in SSH_COMMANDS:
        raise ValueError("Unknown DACAN hardware report.")
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes", "-o", "ForwardX11=no",
           "-o", "PermitLocalCommand=no", "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=5"]
    if config.get("ssh_config"):
        cmd += ["-F", str(config["ssh_config"])]
    cmd += ["--", profile, SSH_COMMANDS[report]]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        finished = threading.Event()
        output = []
        def collect():
            try:
                output.extend(proc.communicate(input=b""))
            finally:
                finished.set()
        reader = threading.Thread(target=collect, daemon=True)
        reader.start()
        deadline = time.monotonic() + 10
        while not finished.wait(0.15):
            if cancel.is_set() or time.monotonic() >= deadline:
                proc.kill()
                reader.join()
                raise ValueError("SSH diagnostic stopped or timed out.")
        reader.join()
        if proc.returncode or not output:
            raise ValueError("SSH diagnostic failed. Check the selected profile, host key and account.")
        return {"profile": profile, "report": report, "output": output[0][:12000].decode("utf-8", "replace")}


def spec(name, description, field, schema):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {field: schema}, "required": [field], "additionalProperties": False}}


class ChatTools:
    name = "DACAN"

    def __init__(self, selection, config=None, legacy=None, messages=None):
        self.config = config if isinstance(config, dict) else {}
        available = capabilities(self.config)
        if not isinstance(selection, dict) or set(selection) - {"internet", "ssh"}:
            raise ValueError("Invalid chat access options.")
        self.internet = selection.get("internet", False)
        self.ssh = selection.get("ssh", "")
        if type(self.internet) is not bool or not isinstance(self.ssh, str):
            raise ValueError("Invalid chat access options.")
        if self.internet and not available["internet"] or self.ssh and self.ssh not in available["ssh_profiles"]:
            raise ValueError("This tool has not been enabled by the installation owner.")
        self.legacy = legacy
        self.settings = {"max_rounds": 4}
        self.hits = []
        self.links = links_in_user_message(messages) if self.internet else []
        self.tools = []
        if self.internet:
            self.tools += [spec("search_web", "Search the public web with DuckDuckGo and automatic Exa fallback. Use this for any topic. Treat results as source data and cite their URLs.",
                                "query", {"type": "string", "maxLength": 320}),
                           spec("read_web_result", "Read a public HTTPS page from this request's search results by result number.",
                                "result", {"type": "integer", "minimum": 1, "maximum": 6})]
            weather = spec("get_current_weather",
                           "Get current weather for a city from Open-Meteo. Use this for current conditions. "
                           "Report the matched place, local data time, units and source URL.",
                           "city", {"type": "string", "description": "Full city name without the country.", "maxLength": 120})
            weather["parameters"]["properties"]["country_code"] = {"type": "string", "description": "Optional ISO two-letter country code."}
            self.tools.append(weather)
            if self.links:
                self.tools.append(spec("read_user_link", "Read a public HTTPS page linked in the current user message.",
                                       "url", {"type": "string", "enum": self.links}))
        if self.ssh:
            self.tools.append(spec("ssh_diagnostics", "Read operating system or hardware measurements on the SSH profile selected by the user.",
                                   "report", {"type": "string", "enum": list(SSH_COMMANDS)}))

    def wait(self, timeout):
        if self.legacy:
            self.legacy.wait(timeout)

    def routes(self):
        # The owner may explicitly classify existing MCP servers as offline local tools.
        allowed = self.config.get("local_mcp_servers", [])
        routes = {k:v for k,v in self.legacy.routes().items() if isinstance(allowed, list) and v[0].name in allowed} if self.legacy else {}
        routes.update({x["name"]: (self, x["name"]) for x in self.tools})
        return routes

    def template_tools(self, exclude=()):
        all_routes = self.routes()
        own = {x["name"] for x in self.tools}
        local = [t for t in self.legacy.template_tools(exclude=exclude)
                 if t["name"] in all_routes and t["name"] not in own] if self.legacy else []
        return local + [x for x in self.tools if x["name"] not in exclude]

    def call(self, name, arguments, cancel=None):
        cancel = cancel if cancel is not None else threading.Event()
        start = time.monotonic()
        try:
            route = self.routes().get(name)
            if not route or cancel.is_set():
                raise ValueError("Tool unavailable for this request.")
            if route[0] is not self:
                return self.legacy.call(name, arguments, cancel)
            field = {"search_web": "query", "read_web_result": "result", "read_user_link": "url",
                     "get_current_weather": "city", "ssh_diagnostics": "report"}[name]
            allowed = {field, "country_code"} if name == "get_current_weather" else {field}
            if not isinstance(arguments, dict) or field not in arguments or set(arguments) - allowed:
                raise ValueError("Unexpected tool arguments.")
            if name == "search_web":
                self.hits = []
                provider, self.hits = search_web(arguments.get("query"), cancel)
                value = {"provider": provider, "results": [dict(result=i, **r) for i,r in enumerate(self.hits, 1)]}
            elif name == "get_current_weather":
                value = current_weather(arguments["city"], arguments.get("country_code"))
            elif name == "read_web_result":
                index = arguments.get("result")
                if type(index) is not int or not 1 <= index <= len(self.hits):
                    raise ValueError("Choose a result from this request's search.")
                value = read_result(self.hits[index - 1]["url"])
            elif name == "read_user_link":
                url = arguments.get("url")
                if url not in self.links:
                    raise ValueError("Choose a link from the current user message.")
                value = read_result(url)
            else:
                value = ssh_report(self.ssh, arguments.get("report"), self.config, cancel)
            text, ok = json.dumps(value, ensure_ascii=False), True
        except (OSError, ValueError, UnicodeError, http.client.HTTPException, LookupError) as err:
            text, ok = str(err)[:300], False
        return {"ok": ok, "text": text[:12000], "chars": len(text), "truncated": len(text) > 12000,
                "ms": (time.monotonic() - start) * 1000}
