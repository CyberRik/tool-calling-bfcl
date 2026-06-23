"""Generate executor-grounded multi-turn ERROR-RECOVERY and ABSTAIN trajectories.

Why this exists
---------------
The EXP5 audit + the gold-history step-eval (docs/GOLD_HISTORY_STEP_EVAL.md) showed
two distinct multi-turn failures, each tied to a different BFCL category:

  * RECOVERY (multi_turn_base / long_context): the model ignores `{"error": ...}`,
    narrates instead of acting, and the run dies under all-or-nothing scoring.
  * ABSTAIN (multi_turn_miss_func / miss_param): the correct move at a turn where a
    function is missing or a parameter is under-specified is to emit NO call (`[]`),
    then act on the NEXT turn once the missing piece arrives. The model instead
    hallucinates a call or over-narrates.

The original 15k recovery set was 100% GorillaFileSystem with 5 skeletons and one
error type. BFCL multi-turn actually spans 8 backends (GorillaFileSystem is only
~25%). This generator is backend-agnostic so we can cover all of them.

How it stays faithful (the key design choice)
---------------------------------------------
It does NOT let an LLM invent tool results. It imports the REAL BFCL backend class,
seeds a NOVEL scenario (our own state + tasks, NOT the BFCL test cases), and
EXECUTES each call to capture authentic `{"error": ...}` / success results.

  * recovery mode: first attempt genuinely errors, the corrective sequence genuinely
    succeeds (verified by re-execution), no already-succeeded call is re-issued, and
    the arc ends with the literal `[]`.
  * abstain mode: the abstain/clarify turn emits natural language with NO tool call
    (matching the existing synthetic_multiturn_abstain/clarify schema); the later
    "act" turn is executor-verified to succeed. miss_func arcs drop the held-out
    tool from the `tools` list so the lesson is "you genuinely lack this tool".

Output format matches the blend's raw schema exactly:
  {"messages": [...openai-chat...], "tools": [...openai tool specs...]}

CPU-only — no teacher / GPU needed (safe to run while training holds the GPU).

Usage (from repo root):
    # recovery arcs for one backend
    python synthetic_data_gen/generate_recovery_multistep.py \\
        --backend trading_bot --mode recovery --num-examples 300 --seed 42 \\
        --output data/train/raw/recovery_trading_bot.jsonl

    # abstain (miss_func + miss_param) arcs
    python synthetic_data_gen/generate_recovery_multistep.py \\
        --backend trading_bot --mode abstain --num-examples 200 --seed 7 \\
        --output data/train/raw/abstain_trading_bot.jsonl
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FUNC_DOC_DIR = (
    REPO_ROOT
    / "data/bfcl/berkeley-function-call-leaderboard/data/multi_turn_func_doc"
)

# ---------------------------------------------------------------------------
# Backend registry. Each backend is a real BFCL stateful class exposing
# `_load_scenario(scenario, long_context=False)` plus the documented methods.
# Loaded lazily so importing one heavy backend can't break the others.
# ---------------------------------------------------------------------------
_PKG = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code"
BACKENDS = {
    "gorilla_file_system": (f"{_PKG}.gorilla_file_system", "GorillaFileSystem"),
    "trading_bot": (f"{_PKG}.trading_bot", "TradingBot"),
    "travel_booking": (f"{_PKG}.travel_booking", "TravelAPI"),
    "vehicle_control": (f"{_PKG}.vehicle_control", "VehicleControlAPI"),
    "message_api": (f"{_PKG}.message_api", "MessageAPI"),
    "posting_api": (f"{_PKG}.posting_api", "TwitterAPI"),
    "ticket_api": (f"{_PKG}.ticket_api", "TicketAPI"),
    "vehicle_control": (f"{_PKG}.vehicle_control", "VehicleControlAPI"),
    "math_api": (f"{_PKG}.math_api", "MathAPI"),
}


def _load_backend_class(backend: str):
    mod_path, cls_name = BACKENDS[backend]
    mod = importlib.import_module(mod_path)
    return getattr(mod, cls_name)


# ---------------------------------------------------------------------------
# Tool specs (wrap BFCL func-doc entries into OpenAI tool format).
# ---------------------------------------------------------------------------
def _load_tools(backend: str, exclude: set[str] | None = None) -> list[dict]:
    exclude = exclude or set()
    fd = FUNC_DOC_DIR / f"{backend}.json"
    raw = [json.loads(line) for line in fd.read_text().splitlines() if line.strip()]
    tools = []
    for fn in raw:
        if fn["name"] in exclude:
            continue
        tools.append({
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "dict", "properties": {}}),
            },
        })
    return tools


# ===========================================================================
# Word banks (file-system scenarios)
# ===========================================================================
ROOT_NAMES = ["workspace", "home", "project", "data", "sandbox"]
DIR_NAMES = ["reports", "documents", "archive", "drafts", "notes", "configs",
             "backups", "media", "research", "invoices"]
FILE_STEMS = ["summary", "budget", "readme", "config", "draft", "minutes",
              "proposal", "ledger", "manifest", "changelog", "todo", "schema"]
FILE_EXTS = [".txt", ".md", ".csv", ".log", ".json"]
SENTENCES = [
    "Quarterly numbers look strong across all regions.",
    "Remember to back up the database before the migration.",
    "The meeting is rescheduled to Thursday at 10am.",
    "Initial draft — needs a second review pass.",
    "All unit tests passed on the latest build.",
    "Vendor invoice is due at the end of the month.",
]


def _rng_file(rng: random.Random) -> str:
    return rng.choice(FILE_STEMS) + rng.choice(FILE_EXTS)


# ===========================================================================
# RECOVERY scenario builders.
# Each returns (scenario_dict, user_text, steps) where steps is a list of
# (func_name, args_dict). steps[0] must error; the final step must succeed.
# ===========================================================================
def _scn_cat_in_subdir(rng):
    root = rng.choice(ROOT_NAMES); sub = rng.choice(DIR_NAMES)
    fname = _rng_file(rng); content = rng.choice(SENTENCES); distractor = _rng_file(rng)
    scenario = {"root": {root: {"type": "directory", "contents": {
        sub: {"type": "directory", "contents": {
            fname: {"type": "file", "content": content}}},
        distractor: {"type": "file", "content": rng.choice(SENTENCES)},
    }}}}
    user = f"Show me the contents of {fname}."
    steps = [("cat", {"file_name": fname}), ("ls", {}),
             ("cd", {"folder": sub}), ("cat", {"file_name": fname})]
    return scenario, user, steps


def _scn_echo_needs_touch(rng):
    root = rng.choice(ROOT_NAMES); fname = _rng_file(rng); content = rng.choice(SENTENCES)
    scenario = {"root": {root: {"type": "directory", "contents": {
        _rng_file(rng): {"type": "file", "content": rng.choice(SENTENCES)}}}}}
    user = f"Save the note '{content}' into a file called {fname}."
    steps = [("echo", {"content": content, "file_name": fname}),
             ("touch", {"file_name": fname}),
             ("echo", {"content": content, "file_name": fname})]
    return scenario, user, steps


def _scn_rm_in_subdir(rng):
    root = rng.choice(ROOT_NAMES); sub = rng.choice(DIR_NAMES); fname = _rng_file(rng)
    scenario = {"root": {root: {"type": "directory", "contents": {
        sub: {"type": "directory", "contents": {
            fname: {"type": "file", "content": rng.choice(SENTENCES)}}}}}}}
    user = f"Delete the file {fname}."
    steps = [("rm", {"file_name": fname}), ("find", {"name": fname}),
             ("cd", {"folder": sub}), ("rm", {"file_name": fname})]
    return scenario, user, steps


def _scn_rmdir_not_empty(rng):
    root = rng.choice(ROOT_NAMES); target = rng.choice(DIR_NAMES); fname = _rng_file(rng)
    scenario = {"root": {root: {"type": "directory", "contents": {
        target: {"type": "directory", "contents": {
            fname: {"type": "file", "content": rng.choice(SENTENCES)}}}}}}}
    user = f"Remove the {target} directory."
    steps = [("rmdir", {"dir_name": target}), ("cd", {"folder": target}),
             ("rm", {"file_name": fname}), ("cd", {"folder": ".."}),
             ("rmdir", {"dir_name": target})]
    return scenario, user, steps


def _scn_mv_rename_in_subdir(rng):
    root = rng.choice(ROOT_NAMES); sub = rng.choice(DIR_NAMES)
    src = _rng_file(rng); dst = _rng_file(rng)
    while dst == src:
        dst = _rng_file(rng)
    scenario = {"root": {root: {"type": "directory", "contents": {
        sub: {"type": "directory", "contents": {
            src: {"type": "file", "content": rng.choice(SENTENCES)}}}}}}}
    user = f"Rename {src} to {dst}."
    steps = [("mv", {"source": src, "destination": dst}),
             ("cd", {"folder": sub}),
             ("mv", {"source": src, "destination": dst})]
    return scenario, user, steps


# ---- TradingBot recovery builders -----------------------------------------
# Error families absent from the file-system data: precondition (auth/login),
# wrong-identifier (company name vs symbol), and resource limits (funds).
TB_STOCKS = {"AAPL": 227.16, "GOOG": 2840.34, "TSLA": 667.92, "MSFT": 310.23,
             "NVDA": 220.34, "ALPH": 1320.45, "OMEG": 457.23}
TB_NAME_TO_SYM = {"Apple": "AAPL", "Google": "GOOG", "Tesla": "TSLA",
                  "Microsoft": "MSFT", "Nvidia": "NVDA", "Alpha Tech": "ALPH",
                  "Omega Industries": "OMEG"}


def _tb_auth_then_order(rng):
    """place_order before logging in -> 'User not authenticated' -> login -> retry."""
    sym = rng.choice(list(TB_STOCKS)); price = TB_STOCKS[sym]; amt = rng.choice([2, 5, 10])
    scenario = {"authenticated": False}
    user = f"Buy {amt} shares of {sym} at ${price}."
    steps = [
        ("place_order", {"order_type": "Buy", "symbol": sym, "price": price, "amount": amt}),
        ("trading_login", {"username": "trader", "password": "pw"}),
        ("place_order", {"order_type": "Buy", "symbol": sym, "price": price, "amount": amt}),
    ]
    return scenario, user, steps


def _tb_unknown_symbol(rng):
    """place_order with a company NAME -> 'Invalid stock symbol' -> look up symbol -> retry."""
    name = rng.choice(list(TB_NAME_TO_SYM)); sym = TB_NAME_TO_SYM[name]
    price = TB_STOCKS[sym]; amt = rng.choice([1, 3, 5])
    scenario = {"authenticated": True}
    user = f"Buy {amt} shares of {name} at ${price}."
    steps = [
        ("place_order", {"order_type": "Buy", "symbol": name, "price": price, "amount": amt}),
        ("get_symbol_by_name", {"name": name}),
        ("place_order", {"order_type": "Buy", "symbol": sym, "price": price, "amount": amt}),
    ]
    return scenario, user, steps


def _tb_insufficient_funds(rng):
    """Buy that exceeds balance -> 'Insufficient funds' -> fund_account -> retry."""
    sym = "ALPH"; price = TB_STOCKS[sym]; amt = rng.choice([10, 12, 15])  # > $10k default
    topup = round(price * amt - 10000 + rng.choice([500, 1000, 2000]), 2)
    scenario = {"authenticated": True}
    user = f"Buy {amt} shares of {sym} at ${price}."
    steps = [
        ("place_order", {"order_type": "Buy", "symbol": sym, "price": price, "amount": amt}),
        ("fund_account", {"amount": topup}),
        ("place_order", {"order_type": "Buy", "symbol": sym, "price": price, "amount": amt}),
    ]
    return scenario, user, steps


# ---- MessageAPI recovery builders -----------------------------------------
MSG_USERS = {"Alice": "USR001", "Bob": "USR002", "Catherine": "USR003", "Daniel": "USR004"}
MSG_NOTES = ["Lunch at noon?", "Are we still on for Friday?", "Please review the draft.",
             "Standup moved to 3pm.", "Thanks for the help yesterday."]


def _msg_login_then_send(rng):
    """send before login -> 'No user is currently logged in' -> login -> retry."""
    name = rng.choice(list(MSG_USERS)); rid = MSG_USERS[name]; note = rng.choice(MSG_NOTES)
    me = rng.choice(list(MSG_USERS.values()))
    scenario = {"current_user": None}
    user = f"Message {name} to say '{note}'."
    steps = [("send_message", {"receiver_id": rid, "message": note}),
             ("message_login", {"user_id": me}),
             ("send_message", {"receiver_id": rid, "message": note})]
    return scenario, user, steps


def _msg_resolve_receiver(rng):
    """send to a NAME -> 'Receiver ID not found' -> get_user_id -> retry."""
    name = rng.choice(list(MSG_USERS)); rid = MSG_USERS[name]; note = rng.choice(MSG_NOTES)
    scenario = {"current_user": "USR001"}
    user = f"Send '{note}' to {name}."
    steps = [("send_message", {"receiver_id": name, "message": note}),
             ("get_user_id", {"user": name}),
             ("send_message", {"receiver_id": rid, "message": note})]
    return scenario, user, steps


# ---- TicketAPI recovery builders ------------------------------------------
TKT_TITLES = ["Printer broken", "Server down", "VPN not connecting",
              "Email outage", "Laptop won't boot", "Access request"]


def _tkt_login_then_create(rng):
    """create before login -> 'User not authenticated' -> login -> retry."""
    title = rng.choice(TKT_TITLES)
    scenario = {"current_user": None}
    user = f"Open a support ticket titled '{title}'."
    steps = [("create_ticket", {"title": title}),
             ("ticket_login", {"username": "alice", "password": "pw"}),
             ("create_ticket", {"title": title})]
    return scenario, user, steps


def _tkt_invalid_priority(rng):
    """create with priority>5 -> 'Invalid priority' -> retry with valid priority."""
    title = rng.choice(TKT_TITLES); bad = rng.choice([6, 7, 9])
    scenario = {"current_user": "alice"}
    user = f"Create a top-priority (level {bad}) ticket '{title}'."
    steps = [("create_ticket", {"title": title, "description": "", "priority": bad}),
             ("create_ticket", {"title": title, "description": "", "priority": 5})]
    return scenario, user, steps


# ---- TwitterAPI recovery builders -----------------------------------------
TW_TWEETS = ["Shipping day!", "Great launch today!", "Coffee fixes everything.",
             "New blog post is live.", "Grateful for the team."]


def _tw_auth_then_post(rng):
    """post before auth -> 'User not authenticated' -> authenticate -> retry."""
    content = rng.choice(TW_TWEETS)
    scenario = {"authenticated": False}
    user = f"Post a tweet: '{content}'."
    steps = [("post_tweet", {"content": content}),
             ("authenticate_twitter", {"username": "john", "password": "john123"}),
             ("post_tweet", {"content": content})]
    return scenario, user, steps


def _tw_auth_then_follow(rng):
    """follow before auth -> 'User not authenticated' -> authenticate -> retry."""
    who = rng.choice(["charlie", "dave", "erin", "frank"])
    scenario = {"authenticated": False}
    user = f"Follow {who} on Twitter."
    steps = [("follow_user", {"username_to_follow": who}),
             ("authenticate_twitter", {"username": "john", "password": "john123"}),
             ("follow_user", {"username_to_follow": who})]
    return scenario, user, steps


# ---- VehicleControlAPI recovery builders ----------------------------------
DOORS_LOCKED = {"driver": "locked", "passenger": "locked",
                "rear_left": "locked", "rear_right": "locked"}


def _veh_brake_then_start(rng):
    """startEngine with brake released -> 'Brake pedal needs to be pressed' -> press -> retry."""
    scenario = {"doorStatus": dict(DOORS_LOCKED), "brakePedalStatus": "released",
                "brakePedalForce": 0.0, "fuelLevel": rng.choice([10.0, 15.0, 30.0])}
    user = "Start the engine."
    steps = [("startEngine", {"ignitionMode": "START"}),
             ("pressBrakePedal", {"pedalPosition": 1.0}),
             ("startEngine", {"ignitionMode": "START"})]
    return scenario, user, steps


def _veh_fill_overflow(rng):
    """fillFuelTank above 50gal capacity -> error -> retry with a valid amount."""
    over = rng.choice([55.0, 60.0, 70.0]); ok = rng.choice([20.0, 30.0, 40.0])
    scenario = {"fuelLevel": 0.0}
    user = f"Fill the fuel tank with {int(over)} gallons."
    steps = [("fillFuelTank", {"fuelAmount": over}),
             ("fillFuelTank", {"fuelAmount": ok})]
    return scenario, user, steps


def _veh_fan_range(rng):
    """adjustClimateControl with fanSpeed>100 -> error -> retry in range."""
    bad = rng.choice([120, 150, 200]); temp = rng.choice([20, 22, 24])
    scenario = {}
    user = f"Set the cabin to {temp}C with the fan at {bad}."
    steps = [("adjustClimateControl", {"temperature": temp, "fanSpeed": bad}),
             ("adjustClimateControl", {"temperature": temp, "fanSpeed": 100})]
    return scenario, user, steps


# ---- MathAPI recovery builders (stateless; wrong-arg -> corrected-arg) ------
def _math_si_unit_fix(rng):
    """si_unit_conversion with an unsupported unit name -> error -> corrected unit."""
    val = rng.choice([5, 42, 100, 250]); src = rng.choice(["cm", "mm", "km"])
    user = f"Convert {val} {src} to meters."
    steps = [("si_unit_conversion", {"value": val, "unit_in": src, "unit_out": "meter"}),
             ("si_unit_conversion", {"value": val, "unit_in": src, "unit_out": "m"})]
    return {}, user, steps


def _math_imperial_unit_fix(rng):
    """imperial_si_conversion with wrong unit token -> error -> corrected token."""
    val = rng.choice([3, 10, 26])
    user = f"Convert {val} kilometers to miles."
    steps = [("imperial_si_conversion", {"value": val, "unit_in": "km", "unit_out": "mile"}),
             ("imperial_si_conversion", {"value": val, "unit_in": "km", "unit_out": "miles"})]
    return {}, user, steps


# ===========================================================================
# Builder registries.
# ===========================================================================
RECOVERY_BUILDERS = {
    "gorilla_file_system": [
        _scn_cat_in_subdir, _scn_echo_needs_touch, _scn_rm_in_subdir,
        _scn_rmdir_not_empty, _scn_mv_rename_in_subdir,
    ],
    "trading_bot": [
        _tb_auth_then_order, _tb_unknown_symbol, _tb_insufficient_funds,
    ],
    "message_api": [_msg_login_then_send, _msg_resolve_receiver],
    "ticket_api": [_tkt_login_then_create, _tkt_invalid_priority],
    "posting_api": [_tw_auth_then_post, _tw_auth_then_follow],
    "vehicle_control": [_veh_brake_then_start, _veh_fill_overflow, _veh_fan_range],
    "math_api": [_math_si_unit_fix, _math_imperial_unit_fix],
}


# ===========================================================================
# ABSTAIN scenario builders.
# Each returns a spec dict:
#   {"kind": "miss_func"|"miss_param",
#    "scenario": {...},
#    "exclude_tools": [name, ...],         # miss_func: dropped from `tools`
#    "abstain_user": str, "abstain_reply": str,   # turn with NO tool call
#    "act_user": str, "act_steps": [(fn,args)...]}  # executor-verified success
# ===========================================================================
def _tb_missfunc_place_order(rng):
    """User wants to trade but place_order isn't available -> refuse -> do a doable lookup."""
    sym = rng.choice(list(TB_STOCKS)); price = TB_STOCKS[sym]; amt = rng.choice([3, 5, 10])
    return {
        "kind": "miss_func",
        "scenario": {"authenticated": True},
        "exclude_tools": ["place_order"],
        "abstain_user": f"Buy {amt} shares of {sym} at ${price}.",
        "abstain_reply": ("I can't place orders — I don't have a tool for that. "
                          "I can look up stock information or your watchlist if that helps."),
        "act_user": f"Alright, what's the current price and volume of {sym}?",
        "act_steps": [("get_stock_info", {"symbol": sym})],
    }


def _tb_missparam_place_order(rng):
    """Under-specified buy (no amount/price) -> clarify -> act once details arrive."""
    sym = rng.choice(list(TB_STOCKS)); price = TB_STOCKS[sym]; amt = rng.choice([2, 5, 8])
    return {
        "kind": "miss_param",
        "scenario": {"authenticated": True},
        "exclude_tools": [],
        "abstain_user": f"Place a buy order for some {sym} shares.",
        "abstain_reply": "Sure — how many shares would you like, and at what price?",
        "act_user": f"Buy {amt} shares at ${price}.",
        "act_steps": [("place_order", {"order_type": "Buy", "symbol": sym,
                                        "price": price, "amount": amt})],
    }


def _msg_missfunc_send(rng):
    name = rng.choice(list(MSG_USERS)); note = rng.choice(MSG_NOTES)
    return {
        "kind": "miss_func",
        "scenario": {"current_user": "USR001"},
        "exclude_tools": ["send_message"],
        "abstain_user": f"Send a message to {name} saying '{note}'.",
        "abstain_reply": ("I can't send messages — I don't have a tool for that. "
                          "I can list the users in the workspace or search messages if that helps."),
        "act_user": "Okay, who are the users in the workspace?",
        "act_steps": [("list_users", {})],
    }


def _msg_missparam_send(rng):
    return {
        "kind": "miss_param",
        "scenario": {"current_user": "USR001"},
        "exclude_tools": [],
        "abstain_user": "Send a message to USR002.",
        "abstain_reply": "Sure — what would you like the message to say?",
        "act_user": "Say 'Are we still on for Friday?'",
        "act_steps": [("send_message", {"receiver_id": "USR002",
                                        "message": "Are we still on for Friday?"})],
    }


def _tkt_missfunc_create(rng):
    seeded = [{"id": 1, "title": "Onboarding", "description": "", "status": "Open",
               "priority": 2, "created_by": "alice"}]
    return {
        "kind": "miss_func",
        "scenario": {"current_user": "alice", "ticket_queue": seeded, "ticket_counter": 2},
        "exclude_tools": ["create_ticket"],
        "abstain_user": "Open a ticket for the broken air conditioning.",
        "abstain_reply": ("I can't create tickets — I don't have a tool for that. "
                          "I can show your existing tickets, though."),
        "act_user": "Show me my open tickets.",
        "act_steps": [("get_user_tickets", {"status": "Open"})],
    }


def _tkt_missparam_create(rng):
    return {
        "kind": "miss_param",
        "scenario": {"current_user": "alice"},
        "exclude_tools": [],
        "abstain_user": "Create a support ticket for me.",
        "abstain_reply": "Of course — what should the ticket title be?",
        "act_user": "Title it 'VPN not connecting'.",
        "act_steps": [("create_ticket", {"title": "VPN not connecting"})],
    }


def _tw_missfunc_post(rng):
    return {
        "kind": "miss_func",
        "scenario": {"authenticated": True},
        "exclude_tools": ["post_tweet"],
        "abstain_user": "Post a tweet announcing our product launch.",
        "abstain_reply": ("I can't post tweets — I don't have a tool for that. "
                          "I can show who you follow or search tweets if that helps."),
        "act_user": "List everyone I'm following.",
        "act_steps": [("list_all_following", {})],
    }


def _tw_missparam_post(rng):
    content = rng.choice(TW_TWEETS)
    return {
        "kind": "miss_param",
        "scenario": {"authenticated": True},
        "exclude_tools": [],
        "abstain_user": "Post a tweet for me.",
        "abstain_reply": "Of course — what should the tweet say?",
        "act_user": f"Tweet: '{content}'.",
        "act_steps": [("post_tweet", {"content": content})],
    }


def _veh_missfunc_start(rng):
    return {
        "kind": "miss_func",
        "scenario": {},
        "exclude_tools": ["startEngine"],
        "abstain_user": "Start the engine.",
        "abstain_reply": ("I can't start the engine — I don't have a tool for that. "
                          "I can adjust the climate control or lock the doors if that helps."),
        "act_user": "Fine, set the cabin temperature to 22 degrees.",
        "act_steps": [("adjustClimateControl", {"temperature": 22})],
    }


def _veh_missparam_climate(rng):
    return {
        "kind": "miss_param",
        "scenario": {},
        "exclude_tools": [],
        "abstain_user": "Adjust the climate control for me.",
        "abstain_reply": "Sure — what temperature would you like me to set?",
        "act_user": "Set it to 21 degrees.",
        "act_steps": [("adjustClimateControl", {"temperature": 21})],
    }


def _math_missfunc_divide(rng):
    a = rng.choice([100, 48, 250]); b = rng.choice([2, 4, 5])
    return {
        "kind": "miss_func",
        "scenario": {},
        "exclude_tools": ["divide"],
        "abstain_user": f"Divide {a} by {b}.",
        "abstain_reply": ("I can't divide — I don't have a tool for that. "
                          "I can add, subtract, or multiply if that helps."),
        "act_user": f"Then just add {a} and {b}.",
        "act_steps": [("add", {"a": a, "b": b})],
    }


def _math_missparam_mean(rng):
    return {
        "kind": "miss_param",
        "scenario": {},
        "exclude_tools": [],
        "abstain_user": "Calculate the average for me.",
        "abstain_reply": "Of course — which numbers would you like me to average?",
        "act_user": "The numbers are 4, 8, and 15.",
        "act_steps": [("mean", {"numbers": [4, 8, 15]})],
    }


ABSTAIN_BUILDERS = {
    "trading_bot": [_tb_missfunc_place_order, _tb_missparam_place_order],
    "message_api": [_msg_missfunc_send, _msg_missparam_send],
    "ticket_api": [_tkt_missfunc_create, _tkt_missparam_create],
    "posting_api": [_tw_missfunc_post, _tw_missparam_post],
    "vehicle_control": [_veh_missfunc_start, _veh_missparam_climate],
    "math_api": [_math_missfunc_divide, _math_missparam_mean],
}


# ===========================================================================
# Execution + assembly
# ===========================================================================
def _render(result) -> str:
    """Stringify a backend return the way BFCL surfaces it to the model."""
    if result is None:
        return "None"
    return json.dumps(result, ensure_ascii=False)


def _is_error(result) -> bool:
    if isinstance(result, dict):
        return "error" in result
    # A few backends signal errors as a list/str (e.g. get_watchlist) — be defensive.
    if isinstance(result, list) and result and isinstance(result[0], str):
        return result[0].lower().startswith("error")
    return False


def _execute(backend_cls, scenario, steps):
    """Run steps against a fresh backend instance; return list of results or None."""
    be = backend_cls()
    loader = getattr(be, "_load_scenario", None)
    if loader is not None:          # stateless backends (MathAPI) have no scenario
        loader(scenario)
    results = []
    for fname, args in steps:
        method = getattr(be, fname, None)
        if method is None:
            return None
        try:
            results.append(method(**args))
        except Exception:
            return None
    return results


def _build_recovery_example(backend_cls, scenario, user, steps, tools) -> dict | None:
    results = _execute(backend_cls, scenario, steps)
    if results is None:
        return None
    # Shape: first attempt errors, final attempt succeeds, no succeeded call re-issued.
    if not _is_error(results[0]) or _is_error(results[-1]):
        return None
    seen_ok: set[str] = set()
    for (fname, args), res in zip(steps, results):
        if not _is_error(res):
            sig = json.dumps([fname, args], sort_keys=True)
            if sig in seen_ok:
                return None
            seen_ok.add(sig)

    messages = [{"role": "user", "content": user}]
    for i, ((fname, args), res) in enumerate(zip(steps, results)):
        cid = f"call_{i}"
        messages.append({"role": "assistant", "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": fname, "arguments": args}}]})
        messages.append({"role": "tool", "content": _render(res), "tool_call_id": cid})
    messages.append({"role": "assistant", "content": "[]"})
    return {"messages": messages, "tools": tools}


def _build_abstain_example(backend_cls, spec, full_tools) -> dict | None:
    # The "act" turn must genuinely succeed against the backend.
    results = _execute(backend_cls, spec["scenario"], spec["act_steps"])
    if results is None or any(_is_error(r) for r in results):
        return None

    tools = [t for t in full_tools
             if t["function"]["name"] not in set(spec.get("exclude_tools", []))]

    messages = [
        {"role": "user", "content": spec["abstain_user"]},
        {"role": "assistant", "content": spec["abstain_reply"]},  # NO tool call
        {"role": "user", "content": spec["act_user"]},
    ]
    for i, ((fname, args), res) in enumerate(zip(spec["act_steps"], results)):
        cid = f"call_{i}"
        messages.append({"role": "assistant", "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": fname, "arguments": args}}]})
        messages.append({"role": "tool", "content": _render(res), "tool_call_id": cid})
    messages.append({"role": "assistant", "content": "[]"})
    return {"messages": messages, "tools": tools}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", default="gorilla_file_system", choices=sorted(BACKENDS))
    ap.add_argument("--mode", default="recovery", choices=["recovery", "abstain"])
    ap.add_argument("--num-examples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path,
                    default=REPO_ROOT / "data/train/raw/synthetic_recovery_multistep.jsonl")
    ap.add_argument("--append", action="store_true",
                    help="Append instead of overwrite (default overwrites).")
    args = ap.parse_args()

    fd = FUNC_DOC_DIR / f"{args.backend}.json"
    if not fd.exists():
        print(f"ERROR: BFCL func doc not found: {fd}", file=sys.stderr)
        sys.exit(1)

    builders = (RECOVERY_BUILDERS if args.mode == "recovery" else ABSTAIN_BUILDERS).get(args.backend)
    if not builders:
        print(f"ERROR: no {args.mode} builders for backend '{args.backend}'.", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(args.seed)
    backend_cls = _load_backend_class(args.backend)
    full_tools = _load_tools(args.backend)

    accepted, skipped = [], 0
    attempts = 0
    while len(accepted) < args.num_examples and attempts < args.num_examples * 30:
        attempts += 1
        builder = builders[len(accepted) % len(builders)] if rng.random() < 0.5 \
            else rng.choice(builders)
        if args.mode == "recovery":
            scenario, user, steps = builder(rng)
            ex = _build_recovery_example(backend_cls, scenario, user, steps, full_tools)
        else:
            spec = builder(rng)
            ex = _build_abstain_example(backend_cls, spec, full_tools)
        if ex is None:
            skipped += 1
            continue
        accepted.append(ex)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    with open(args.output, mode, encoding="utf-8") as fh:
        for ex in accepted:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Done [{args.backend}/{args.mode}]: {len(accepted)} written, "
          f"{skipped} skipped (failed shape check).")
    print(f"Output: {args.output} (mode={'append' if args.append else 'overwrite'})")


if __name__ == "__main__":
    main()
