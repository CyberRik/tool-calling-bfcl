"""Demo tools for the scoped tool-calling demo.

Six tools exposed to the model as OpenAI function schemas (`TOOLS`) plus a
`dispatch(name, arguments)` executor that runs them and returns a SHORT string
result (what the model sees as the `tool` message content).

Hybrid backend (chosen for a reliable recorded demo):
  * Real, keyless : get_weather (Open-Meteo), convert_currency (frankfurter.app),
                    create_file (writes a real local file under demo/output/).
  * Deterministic : web_search, send_email, get_calendar (canned realistic data).

Every real call is wrapped so a network failure falls back to a realistic
canned value — the demo never breaks live. Uses only the stdlib (urllib) so no
extra deps beyond what's already installed.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

_HTTP_TIMEOUT = 6  # seconds; keep short so a hang can't stall the demo


def _get_json(url: str) -> dict | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "toolcalllm-demo/1.0"})
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Tool schemas (OpenAI function-calling format)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name, e.g. 'Tokyo'"}
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount of money from one currency to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Amount to convert"},
                    "from_currency": {"type": "string", "description": "3-letter code, e.g. 'USD'"},
                    "to_currency": {"type": "string", "description": "3-letter code, e.g. 'JPY'"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web and return the top results for a query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create a text file with the given name and content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File name, e.g. 'plan.txt'"},
                    "content": {"type": "string", "description": "Text to write into the file"},
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email to a recipient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email address or name"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_calendar",
            "description": "Get the calendar events for a given date (YYYY-MM-DD, or 'today').",
            "parameters": {
                "type": "object",
                "properties": {
                    "day": {"type": "string", "description": "Date as YYYY-MM-DD or 'today'"}
                },
                "required": ["day"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Executors
# ---------------------------------------------------------------------------

_WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "rime fog", 51: "light drizzle", 53: "drizzle", 55: "dense drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
    75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm w/ hail", 99: "thunderstorm w/ heavy hail",
}

# Canned fallbacks so a network hiccup never breaks the recording.
_WEATHER_FALLBACK = {
    "tokyo": "Tokyo: 18°C, partly cloudy, wind 12 km/h.",
    "paris": "Paris: 11°C, overcast, wind 18 km/h.",
    "new york": "New York: 14°C, light rain, wind 22 km/h.",
}


def get_weather(location: str) -> str:
    geo = _get_json(
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": location, "count": 1})
    )
    if geo and geo.get("results"):
        r = geo["results"][0]
        fc = _get_json(
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode({
                "latitude": r["latitude"], "longitude": r["longitude"],
                "current": "temperature_2m,weather_code,wind_speed_10m",
            })
        )
        if fc and fc.get("current"):
            c = fc["current"]
            temp, wind = c.get("temperature_2m"), c.get("wind_speed_10m")
            if temp is not None and wind is not None:
                desc = _WMO.get(int(c.get("weather_code", -1)), "clear")
                name = r.get("name", location)
                return f"{name}: {round(temp)}°C, {desc}, wind {round(wind)} km/h."
    # fall through to canned fallback on missing fields / network failure
    return _WEATHER_FALLBACK.get(location.strip().lower(),
                                 f"{location}: 16°C, partly cloudy, wind 10 km/h.")


def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    amount = float(amount)
    fc, tc = from_currency.upper(), to_currency.upper()
    data = _get_json(
        "https://api.frankfurter.app/latest?"
        + urllib.parse.urlencode({"amount": amount, "from": fc, "to": tc})
    )
    if data and data.get("rates", {}).get(tc) is not None:
        return f"{amount:g} {fc} = {data['rates'][tc]:.2f} {tc}."
    # Fallback static rates (approximate) so the demo always answers.
    rates = {("USD", "JPY"): 157.0, ("USD", "EUR"): 0.92, ("USD", "GBP"): 0.79,
             ("EUR", "JPY"): 170.0, ("EUR", "USD"): 1.09}
    rate = rates.get((fc, tc))
    if rate:
        return f"{amount:g} {fc} = {amount * rate:.2f} {tc}."
    return f"Converted {amount:g} {fc} to {tc} (rate unavailable, approx)."


_SEARCH_CANNED = {
    "sushi": [
        "Sushi Tokami (Ginza) — Michelin-starred edomae sushi, ¥¥¥¥.",
        "Uobei Shibuya — fast conveyor sushi, budget-friendly, near the station.",
        "Sushi no Midori (Shibuya) — popular, great value, expect a queue.",
    ],
    "restaurant": [
        "Narisawa (Minato) — innovative Japanese, World's 50 Best.",
        "Den (Jimbocho) — playful kaiseki, 2 Michelin stars.",
        "Afuri (multiple) — yuzu shio ramen, casual.",
    ],
}


def web_search(query: str) -> str:
    q = query.lower()
    for key, results in _SEARCH_CANNED.items():
        if key in q:
            return "Top results:\n- " + "\n- ".join(results)
    return ("Top results:\n- Wikipedia: overview article.\n"
            "- Official site: primary source.\n- News: recent coverage.")


def create_file(filename: str, content: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name) or "file.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / safe
    path.write_text(content, encoding="utf-8")
    return f"Created '{safe}' ({len(content)} chars) at {path}."


def send_email(to: str, subject: str, body: str) -> str:
    return f"Email sent to {to} — subject: \"{subject}\" ({len(body)} chars)."


def get_calendar(day: str) -> str:
    d = date.today().isoformat() if str(day).lower() == "today" else day
    return (f"Calendar for {d}:\n- 10:00 Standup\n- 13:00 Mid-term presentation\n"
            f"- 16:30 Demo recording")


_DISPATCH = {
    "get_weather": get_weather,
    "convert_currency": convert_currency,
    "web_search": web_search,
    "create_file": create_file,
    "send_email": send_email,
    "get_calendar": get_calendar,
}


def dispatch(name: str, arguments: dict | str) -> str:
    """Execute a tool by name with arguments (dict or JSON string). Always
    returns a string; never raises (so the demo loop can't crash)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return f"[error] could not parse arguments for {name}: {arguments!r}"
    if not isinstance(arguments, dict):
        arguments = {}
    fn = _DISPATCH.get(name)
    if fn is None:
        return f"[error] unknown tool: {name}"
    try:
        return str(fn(**arguments))
    except TypeError as e:
        return f"[error] bad arguments for {name}: {e}"
    except Exception as e:  # noqa: BLE001 — demo must never crash on a tool
        return f"[error] {name} failed: {e}"


if __name__ == "__main__":
    # Quick manual smoke test.
    for n, a in [
        ("get_weather", {"location": "Tokyo"}),
        ("convert_currency", {"amount": 500, "from_currency": "USD", "to_currency": "JPY"}),
        ("web_search", {"query": "sushi in Shibuya"}),
        ("create_file", {"filename": "plan.txt", "content": "Sushi no Midori, Shibuya."}),
        ("send_email", {"to": "team@x.com", "subject": "Demo", "body": "ready"}),
        ("get_calendar", {"day": "today"}),
    ]:
        print(f"{n}({a}) -> {dispatch(n, a)}")
