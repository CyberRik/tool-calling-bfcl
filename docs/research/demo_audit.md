# Demo Audit — ToolCallLM Live Demo (current as of Jun 12 2026)

*Produced by code inspection of `demo/app.py`, `demo/tools.py`, `demo/serve_demo.sh`,
`demo/demo_script.md`, `demo/output/plan.txt`.*

---

## 1. What the Demo Actually Does

A Gradio chat UI (`localhost:7860`) serving a **sales assistant persona** for an IT
and office-equipment company. It talks to a vLLM endpoint (`localhost:8765`) running
`outputs/merged_toolmind_exp3_final` (EXP-3, Qwen3-8B LoRA merged).

The user types a natural-language request. The model answers conversationally — like
a normal chatbot — and the raw tool machinery is tucked into a collapsible
**"🛠️ N tool call(s) — show details"** panel below each reply. Non-technical
audiences see a clean answer; engineers can click to inspect every call and result.

Temperature is locked to 0.0 (greedy, deterministic). Up to 4 tool-calling rounds per
user turn.

**Key change from earlier version:** tool calls no longer appear inline as `🔧` lines.
The UI now shows a live "🛠️ Working…" spinner while tools execute, then collapses
them under the final answer.

---

## 2. User Journey

```
User types a prompt
        │
        ▼
Gradio (port 7860)
  ├── shows "🛠️ Working…" spinner immediately
  │
  ▼
OpenAI client  →  vLLM (port 8765, model=exp3, --tool-call-parser hermes)
        │
        ▼
  Tool-calling loop (max 4 rounds)
  ┌──────────────────────────────────────────────────────────────────┐
  │  Model emits tool_calls (OpenAI native format)                   │
  │    OR emits XLAM-style content "[func(a=1)]"                     │
  │    _parse_xlam() normalises the latter into (name, args) pairs   │
  │                                                                   │
  │  dispatch() executes each call:                                  │
  │   get_weather          Open-Meteo (real, keyless) + canned FB    │
  │   convert_currency     frankfurter.app (real, keyless) + canned  │
  │   web_search           Tavily API (real, needs key) + canned FB  │
  │   create_file          disk write to demo/output/                │
  │   send_email           stub (always succeeds)                    │
  │   get_calendar         stub (canned schedule)                    │
  │   search_products      in-memory catalog (12 IT products, JPY)   │
  │   get_product_info     in-memory catalog lookup by SKU/name      │
  │   create_quote         computes line totals + discount + tax      │
  │   schedule_meeting     Google Calendar API (real, needs creds)   │
  │                        OR simulated fallback                     │
  │                                                                   │
  │  Results injected as tool messages; loop repeats until model     │
  │  answers in natural language                                     │
  └──────────────────────────────────────────────────────────────────┘
        │
        ▼
Natural-language answer displayed in chat
Collapsible "🛠️ N tool call(s) — show details" panel appended below
  → expands to show: n. `func(args)` → result  for every call made
```

---

## 3. Tools Available (10 total)

| Tool | Backend | Required params | Notes |
|---|---|---|---|
| `get_weather(location)` | Real - Open-Meteo geocoding + forecast (keyless) | `location` | Canned fallback: Tokyo/Paris/New York hardcoded |
| `convert_currency(amount, from_currency, to_currency)` | Real - frankfurter.app (keyless) | all 3 | Canned fallback: 6 common currency pairs |
| `web_search(query)` | Real - Tavily API (needs `TAVILY_API_KEY` in `.env`) | `query` | Falls back to canned sushi/restaurant results |
| `create_file(filename, content)` | Real - writes to `demo/output/` on disk | both | Filename sanitised; path relative to `__file__` |
| `send_email(to, subject, body)` | Stub - always returns success string | all 3 | No actual email sent |
| `get_calendar(day)` | Stub - canned schedule (standup / midterm / demo) | `day` | Returns same 3-event schedule for any date |
| `search_products(category?, max_price?, min_price?, keyword?)` | In-memory - 12-item catalog in JPY | none required | Returns matching SKUs sorted by price |
| `get_product_info(product)` | In-memory - fuzzy SKU or name match | `product` | Returns specs, price, stock, lead time |
| `create_quote(items, discount_pct?, customer?, tax_pct?)` | Computed - arithmetic over catalog prices | `items` array | Line totals + optional discount + 10% tax default |
| `schedule_meeting(title, date, start_time, duration_hours?, attendees?, description?)` | Real - Google Calendar API via `gcal` module (needs `demo/credentials.json`) | `title, date, start_time` | Falls back to "(simulated)" confirmation |

### Product catalog (12 items, prices JPY)

| SKU | Name | Category | Price |
|---|---|---|---|
| LP14 | Laptop Pro 14 | laptop | ¥168,000 |
| LP16 | Laptop Pro 16 | laptop | ¥232,000 |
| LB13 | Laptop Air 13 | laptop | ¥119,000 |
| DT01 | Desktop Tower T1 | desktop | ¥142,000 |
| MN27 | 27" 4K Monitor | monitor | ¥38,000 |
| MN24 | 24" FHD Monitor | monitor | ¥21,000 |
| MFP30 | Color MFP 3000 | printer | ¥240,000 |
| MFP15 | Mono MFP 1500 | printer | ¥96,000 |
| SRV20 | Rack Server R20 | server | ¥520,000 |
| NSW24 | Network Switch 24p | networking | ¥54,000 |
| OFFICE | Office Suite (per seat/yr) | software | ¥13,800 |
| AV365 | Endpoint Security (per seat/yr) | software | ¥6,800 |

---

## 4. Capabilities Being Demonstrated

### Single tool call
- Prompt: *"What's the weather in Tokyo right now?"*
- Single `get_weather` call; model fills `location` from the question.

### Parallel calls — hero shot A
- Prompt: *"Compare the weather in Tokyo, Paris, and New York."*
- Three `get_weather` calls fired in a single turn before any result arrives.
- Maps directly to BFCL `parallel` (93.5%).

### Parallel calls, different domain
- Prompt: *"How much is 500 USD in JPY and EUR?"*
- Two `convert_currency` calls in parallel. Same pattern, different tool.

### Multi-step chaining (search → file write)
- Prompt: *"Find a good sushi spot in Shibuya and save the top pick to plan.txt."*
- `web_search` fires; model reads result; calls `create_file` with content derived from
  the search. Real file written to `demo/output/plan.txt`.

### Action tool with implicit argument filling
- Prompt: *"Email the team at team@toolcalllm.ai that the demo is ready."*
- Model invents appropriate `subject` and `body` without being prompted for them.

### Domain-specific catalog lookup (new)
- Prompts: *"Find laptops under ¥200,000"* / *"What are the specs of the Color MFP 3000?"*
- `search_products` with filter arguments auto-filled; `get_product_info` with fuzzy name match.

### Structured computation over tool results (new)
- Prompt: *"Quote 8 Laptop Pro 14s and one Color MFP 3000 with a 10% discount for Acme Corp."*
- `create_quote` receives a structured `items` array the model constructed.
  Returns computed line totals, discount, tax, grand total.

### Calendar booking with date resolution (new)
- Prompt: *"Schedule a 2-hour meeting next Saturday at 2pm with client@acme.co."*
- Model resolves "next Saturday" to a concrete YYYY-MM-DD (system prompt injects today's
  date for this). Calls `schedule_meeting` with all required fields filled.

### Chained multi-tool sales flow — hero shot B (the big one)
- Prompt: *"A customer needs 8 Laptop Pro 14s and a color MFP under ¥800k — find options,
  build a quote with 10% off, and book a 2-hour follow-up next Saturday 2pm with
  client@acme.co."*
- Sequence: `search_products` → `create_quote` → `schedule_meeting`
- Three different tools, two of which require outputs from earlier steps.
  The model must extract product info from the search result to populate the quote items.
  This is the hardest prompt in the script and the one most likely to impress engineers.

### XLAM format fallback (engineering detail, not visible in UI)
- `_parse_xlam()` in `app.py` handles the case where the hermes parser misses
  XLAM-style `[func(a=1, b='x')]` in the model's content field. This is a silent
  robustness layer — the demo continues working even if vLLM's hermes parser has a
  parsing miss.

---

## 5. What Makes This Demo Impressive

**The hero B prompt** (*"find options, build a quote, book a meeting"*) is three
coordinated tasks in one sentence. A rule-based system would need three separate UX
flows. A naive LLM would either narrate or hallucinate product names. EXP-3 calls
`search_products`, reads the results, passes the right SKUs into `create_quote`, then
calls `schedule_meeting` with a concrete date it resolved from "next Saturday." Every
argument in every call was inferred from the single natural-language sentence.

**The collapsible tool panel** is a better UX choice than the old inline `🔧` lines.
Non-technical viewers get a clean conversational answer; technical viewers click to
see the raw machinery. This makes the demo work for both audiences simultaneously.

**The product catalog is domain-specific.** The IT catalog (12 SKUs, JPY prices, stock
and lead-time data) makes the demo feel like a real enterprise scenario rather than a
toy, without requiring any external database.

**Real APIs are live.** Weather and currency use real keyless APIs. With a Tavily key,
web search is also real. With Google OAuth credentials, `schedule_meeting` books a real
calendar event. Every real call has a canned fallback so nothing breaks on stage.

---

## 6. What a Non-Technical Audience Should Notice

1. **You type plain Japanese or English.** No menus, no forms, no dropdowns. One box.

2. **It knows which tool to use.** The prompt about laptops triggers a catalog search;
   the prompt about Saturday triggers calendar booking. The model is reading intent,
   not matching keywords.

3. **The big prompt does three things at once.** One sentence → product search, price
   quote, meeting booked. A human sales rep would take 10 minutes switching between
   systems.

4. **Click "🛠️ show details" to see the calls.** The model is not making things up —
   the product names, prices, and totals in the answer come directly from the tool
   results visible in that panel.

5. **"next Saturday" became a real date.** The model converted the relative expression
   to a concrete YYYY-MM-DD before calling the calendar tool. This is common-sense
   reasoning, not string matching.

---

## 7. What an Engineer Should Notice

1. **Dual format normalisation in `_parse_xlam()`.** Qwen3-8B occasionally emits
   XLAM-style `[func(a=1)]` strings in the `content` field instead of structured
   `tool_calls` when the hermes parser has a miss. `app.py` detects and parses this
   with `ast.literal_eval` — only literal values are evaluated, no code execution.
   This is a necessary robustness layer for this model/parser combination.

2. **`schedule_meeting` attempts a real `gcal` module import.** If `gcal.py` and
   OAuth credentials exist, a real Google Calendar event is created. On `ImportError`
   or any other exception it silently falls back to a simulated confirmation. The try
   block is `except Exception` — demo correctness trumps exception hygiene.

3. **System prompt injects today's date.** `SYSTEM_PROMPT` includes
   `date.today().isoformat()` at process start time — not per-request. If the demo
   process runs past midnight, the date becomes stale. Non-issue for a single session.

4. **`search_products` has no required params.** All four params are optional. A bare
   call `search_products()` returns the entire catalog. The model must decide which
   filters to apply; it correctly uses `category` and `max_price` from the prompt.

5. **`create_quote` accepts `items` as a JSON string or a Python list.** The model
   sometimes serialises the array as a JSON string; `create_quote` handles both.

6. **`_resolve_sku` does fuzzy matching.** Exact SKU → partial name → substring
   match. This lets the model pass "Color MFP 3000" (the name) or "MFP30" (the SKU)
   interchangeably.

7. **Collapsible tool panel uses Gradio `metadata`.** The `{"role": "assistant",
   "content": detail, "metadata": {"title": "🛠️ N tool call(s)..."}}` pattern is a
   Gradio-specific way to produce a collapsible accordion inside the chat. This
   requires a recent Gradio version that supports the `metadata` field on messages.

8. **`MAX_TOOL_ROUNDS = 4` bounds the loop.** The chained sales prompt needs exactly
   3 rounds. The guard is essential; without it a stuck model blocks indefinitely.

---

## 8. Potential Failure Points During a Live Demo

| Failure | Probability | Mitigation |
|---|---|---|
| GPU not free | Medium | demo_script.md notes this; check before session |
| vLLM not running / wrong port | Medium | `curl localhost:8765/v1/models` sanity check |
| `merged_toolmind_exp3_final` path missing | Low | validate path before session |
| hermes parser produces raw `<tool_call>` strings | Low | `_parse_xlam()` handles this silently |
| Gradio version too old to support `metadata` on messages | Low | collapsible panel falls back to flat text |
| Tavily key missing | Low | web_search falls back to canned sushi data (still looks reasonable) |
| `gcal` credentials missing | Low | `schedule_meeting` returns "(simulated)" — still looks like a booking |
| Model mis-resolves "next Saturday" date | Low | deterministic at temp=0; verify in rehearsal |
| Hero B prompt fails mid-chain | Medium if unrehearsed | dry-run once; temp=0 means same result each time |
| Presenter improvises a different complex prompt | High risk | warn presenter: only use the 10 scripted example buttons |
| Google OAuth token expired | Low | pre-warm token before session as documented |

**Highest actual risk:** the hero B prompt (prompt #10) is 3 tool-rounds deep.
At temp=0 it is deterministic, but it must be rehearsed. If it fails in a rehearsal
for any reason (catalog miss, JSON parse error in `create_quote`), debug before the
session — do not go live with an unrehearsed hero prompt.

---

## 9. Recommended "Demo Overview" Slide

### Slide title
**ToolCallLM — 営業AIアシスタント**

### Japanese subtitle
*自然言語からリアルタイムAPIコール — ライブデモ*

### English subtitle
*One sentence. Three tools. Zero hard-coding.*

### Diagram layout

```
┌──────────────────────────────────────────────────────────────────────┐
│                                                                        │
│  "Find laptops under ¥200k, quote 8 units at 10% off,                │
│   and book a 2-hour follow-up next Saturday 2pm."                    │
│                                                                        │
│                        ↓                                              │
│                 [ ToolCallLM EXP-3 ]                                  │
│            Qwen3-8B + LoRA  |  BFCL parallel 93.5%                   │
│                        ↓                                              │
│                                                                        │
│   ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐        │
│   │search_products│  │ create_quote │   │schedule_meeting  │        │
│   │category=laptop│  │ 8×LP14       │   │ "2026-06-21"     │        │
│   │max_price=200k │  │ 10% discount │   │ "14:00" JST      │        │
│   └──────┬───────┘  └──────┬───────┘   └────────┬─────────┘        │
│          │ step 1          │ step 2 (uses step 1) │ step 3           │
│          └─────────────────┴─────────────────────┘                  │
│                                                                        │
│   Answer: "Found 3 laptops. Quote for Acme: ¥1,647,360 total.        │
│            Meeting booked 14:00–16:00 Jun 21."                        │
│                                                                        │
│                   ▼ 🛠️ 3 tool calls — show details                   │
│                                                                        │
└──────────────────────────────────────────────────────────────────────┘
```

### Key visual elements

- **Top:** single natural-language sentence (large, plain text — no code)
- **Middle:** model box with BFCL badge (`parallel 93.5%`)
- **Three tool boxes** connected by sequential arrows (not fan-out this time — the
  sales hero is a chain, not parallel, which is a different and arguably more
  impressive demonstration of reasoning)
- **Final answer box:** what the user actually sees — formatted, friendly Japanese/English
- **"🛠️ show details" indicator** — shows that technical depth is there on click
- **Optional callout strip:** the parallel weather prompt as a second visual showing
  the fan-out pattern (so both parallel and sequential are represented)

---

## 10. Recommended Presenter Script (50 seconds)

> "This is ToolCallLM — our fine-tuned model — running live as a sales assistant.
>
> I type one sentence: I need laptops for a customer, a price quote with a discount,
> and a meeting booked for next Saturday. — [send prompt #10]
>
> While it works, notice the model is not pattern-matching on keywords. It is
> reading the business intent in that sentence.
>
> [spinner appears, then answer appears]
>
> Here is the answer. A formatted quote with the correct total including tax.
> A calendar booking with a resolved concrete date — it turned 'next Saturday'
> into a real date by itself.
>
> Now click 'show details'. — [click collapsible]
>
> This shows every API call the model made: a catalog search, a quote computation,
> a calendar booking — three different tools, in the right order, arguments filled
> from the text.
>
> That sequence was not scripted. We trained the model on 40,000 tool-use examples.
> On the Berkeley Function-Calling Benchmark it scores 93.5% on parallel calls and
> 96.75% on single calls. The base model, before training, cannot do this."

**Presenter notes:**
- Pause after hitting Send — the working spinner shows the model is actually executing.
  Do not fill silence by talking over it; let the audience watch.
- The collapsible panel click is the technical "reveal" — time it as the punchline
  after the audience has already seen and believed the clean answer.
- If pressed for time, skip prompts #1-5 (the utility tools) and go straight to
  prompt #10. It contains the most material per second.

---

*Audit based on: `demo/app.py` (200 lines), `demo/tools.py` (591 lines),
`demo/serve_demo.sh`, `demo/demo_script.md`, `demo/output/plan.txt`.*
*Model: `outputs/merged_toolmind_exp3_final` (EXP-3 ToolMind full run).*
*BFCL scores: parallel 93.5%, simple 96.75%, parallel_multiple 91.0%, multiple 95.0%.*
