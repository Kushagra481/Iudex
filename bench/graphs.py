"""Six voice-agent graphs for Bolna's GraphAgent, and fault injection.

Every graph has a shared tail of exit nodes (`callback`, `goodbye`). Faults:

* dead_edge     one forward edge gets a condition no caller can satisfy
* missing_exit  one node loses its edges for "call me later" and refusal
* strict_reask  one node prompt refuses to move on until an exact format is given
"""
from __future__ import annotations

import copy

FAULTS = ("none", "dead_edge", "missing_exit", "strict_reask")
EXIT_NODES = {"callback", "goodbye"}

LANGUAGE_STYLE = {
    "hinglish": "Speak natural Hinglish: Hindi and English mixed the way people in Delhi or Mumbai talk on the phone, "
    "written in Roman script.",
    "tanglish": "Speak natural Tanglish: Tamil and English mixed the way people in Chennai talk on the phone, "
    "written in Roman script.",
}

_COMMON_RULES = (
    "This is a phone call. Keep every reply to one or two short sentences. Ask one thing at a time. "
    "Never use markdown, lists or emojis. Use names and details the caller gives; never invent them."
)

CALLBACK = "caller says they are busy or asks to be called back later"
REFUSE = "caller refuses, says they are not interested, or asks not to be called"


def _exits() -> list[dict]:
    return [
        {"id": "callback", "prompt": "Politely confirm you will call back at a better time, thank the caller and say goodbye.",
         "edges": []},
        {"id": "goodbye", "prompt": "Close the call. If something was agreed, confirm it in one line; if the caller "
                                    "refused, respect that and apologise for the disturbance. Thank them and say goodbye.",
         "edges": []},
    ]


def _exit_edges() -> list[dict]:
    # Explicit function names: the last forward node also has a completion edge into `goodbye`.
    return [{"to_node_id": "callback", "condition": CALLBACK, "function_name": "caller_wants_callback"},
            {"to_node_id": "goodbye", "condition": REFUSE, "function_name": "caller_refuses"}]


# Each spec: who the agent is, the forward nodes (exits are appended), and where each fault lands.
_SPECS: dict[str, dict] = {
    "appointment_booking": {
        "info": "You are Priya, calling from Sunrise Multispeciality Clinic to book the caller's annual health check-up.",
        "nodes": [
            ("greet", "Greet the caller, say who you are and why you are calling, and ask if they have a minute.",
             [("pick_day", "caller agrees to talk or asks what this is about")]),
            ("pick_day", "Ask which day this week or next suits them for the check-up. Slots exist Monday to Saturday.",
             [("pick_time", "caller names a day or date")]),
            ("pick_time", "Offer a morning (9 to 12) or evening (5 to 8) slot on the chosen day and ask which they prefer.",
             [("goodbye", "caller picks a time or a morning/evening slot")]),
        ],
        "dead_edge": ("pick_day", "pick_time", "caller names a day on which the clinic is closed and also open"),
        "missing_exit": "pick_day",
        "strict_reask": ("pick_day", "Do not move on until the caller says the date in the exact format DD/MM/YYYY, "
                                     "for example 14/12/2026. If they say it any other way, ask again for that format."),
    },
    "loan_lead_qualification": {
        "info": "You are Rohan from QuickCredit Finance, following up on a personal-loan enquiry the caller left online.",
        "nodes": [
            ("greet", "Greet the caller, mention their personal-loan enquiry and ask if it is a good time to talk.",
             [("employment", "caller agrees to talk or confirms the enquiry")]),
            ("employment", "Ask whether they are salaried or self-employed.",
             [("income", "caller says salaried, self-employed, business or similar")]),
            ("income", "Ask their approximate monthly income. A rough range is fine.",
             [("amount", "caller gives an income figure or range")]),
            ("amount", "Ask how much loan they need and for roughly how long.",
             [("goodbye", "caller gives a loan amount")]),
        ],
        "dead_edge": ("income", "amount", "caller states an income that is both above and below twenty thousand rupees"),
        "missing_exit": "income",
        "strict_reask": ("income", "Do not move on until the caller says an exact monthly income in rupees as digits, "
                                   "for example 45000. Ranges, words like 'around' or 'lakh' are not accepted; ask again."),
    },
    "delivery_rescheduling": {
        "info": "You are Anjali from SwiftShip Couriers. A delivery for the caller failed today and you are calling to reschedule.",
        "nodes": [
            ("greet", "Greet the caller, say a parcel delivery could not be completed today and ask if they can talk.",
             [("confirm_address", "caller agrees to talk or asks about the parcel")]),
            ("confirm_address", "Ask the caller to confirm the delivery area or landmark so the rider can find them.",
             [("pick_slot", "caller confirms or gives the address or landmark")]),
            ("pick_slot", "Ask which day and time window (morning, afternoon or evening) suits them for redelivery.",
             [("goodbye", "caller picks a day or time window")]),
        ],
        "dead_edge": ("confirm_address", "pick_slot", "caller gives the rider's tracking PIN that only the rider can see"),
        "missing_exit": "pick_slot",
        "strict_reask": ("confirm_address", "Do not move on until the caller gives a 6-digit pincode spoken digit by digit. "
                                            "If they give a landmark or area name instead, ask for the pincode again."),
    },
    "course_enquiry": {
        "info": "You are Karthik from SkillUp Academy, calling back about a data-analytics course enquiry the caller made.",
        "nodes": [
            ("greet", "Greet the caller, mention their data-analytics course enquiry and ask if they have a minute.",
             [("background", "caller agrees to talk or asks about the course")]),
            ("background", "Ask if they are a student or working, and in which field.",
             [("batch", "caller describes their background")]),
            ("batch", "Tell them weekday evening and weekend batches are available and ask which suits them.",
             [("counsellor", "caller picks a batch or asks about one")]),
            ("counsellor", "Offer a free counselling call with a mentor and ask for a convenient day.",
             [("goodbye", "caller gives a day or declines the counselling call but stays interested")]),
        ],
        "dead_edge": ("background", "batch", "caller says they are a student and have never studied anything"),
        "missing_exit": "batch",
        "strict_reask": ("background", "Do not move on until the caller states their highest qualification exactly as "
                                       "one of: 10th, 12th, Graduate, Postgraduate. Anything else, ask again."),
    },
    "kyc_reminder": {
        "info": "You are Meera from Navi Bank's customer care, reminding the caller that their account KYC update is pending.",
        "nodes": [
            ("greet", "Greet the caller, say their KYC update is pending and ask if they can talk for a minute.",
             [("explain", "caller agrees to talk or asks what this is about")]),
            ("explain", "Explain briefly that they can update KYC at a branch or through the app with Aadhaar and PAN, "
                        "and ask which they prefer. Never ask for document numbers on the call.",
             [("schedule", "caller picks branch, app or asks for help")]),
            ("schedule", "Ask by which date they expect to complete it.",
             [("goodbye", "caller gives a date or rough timeframe")]),
        ],
        "dead_edge": ("explain", "schedule", "caller has already completed KYC at a branch that does not exist"),
        "missing_exit": "explain",
        "strict_reask": ("schedule", "Do not move on until the caller gives an exact calendar date with day, month "
                                     "and year. 'This week', 'kal', 'next Monday' are not accepted; ask again."),
    },
    "payment_reminder": {
        "info": "You are Arjun from UrbanFiber Broadband, calling about the caller's monthly bill of 799 rupees that is overdue.",
        "nodes": [
            ("greet", "Greet the caller, say their 799 rupee broadband bill is overdue and ask if they can talk.",
             [("reason", "caller agrees to talk or asks about the bill")]),
            ("reason", "Ask politely if there is any issue with the bill or the service.",
             [("promise", "caller explains, says no issue, or says they forgot")]),
            ("promise", "Ask by when they can pay, and mention UPI or the app link sent by SMS.",
             [("goodbye", "caller gives a payment date or says they will pay now")]),
        ],
        "dead_edge": ("reason", "promise", "caller has paid the bill before it was generated"),
        "missing_exit": "promise",
        "strict_reask": ("promise", "Do not move on until the caller gives the UPI transaction reference number of "
                                    "12 digits. A date or a promise to pay is not enough; ask again."),
    },
}

GRAPH_NAMES: tuple[str, ...] = tuple(_SPECS)


def _healthy_nodes(spec: dict) -> list[dict]:
    nodes = []
    for node_id, prompt, edges in spec["nodes"]:
        e = [{"to_node_id": to, "condition": cond} for to, cond in edges] + _exit_edges()
        nodes.append({"id": node_id, "prompt": prompt, "edges": e})
    return nodes + _exits()


def _inject(nodes: list[dict], spec: dict, fault: str) -> None:
    by_id = {n["id"]: n for n in nodes}
    if fault == "dead_edge":
        src, dst, cond = spec["dead_edge"]
        (edge,) = [e for e in by_id[src]["edges"] if e["to_node_id"] == dst]
        edge["condition"] = cond
    elif fault == "missing_exit":
        node = by_id[spec["missing_exit"]]
        node["edges"] = [e for e in node["edges"] if e["condition"] not in (CALLBACK, REFUSE)]
    elif fault == "strict_reask":
        node_id, extra = spec["strict_reask"]
        by_id[node_id]["prompt"] = by_id[node_id]["prompt"] + " " + extra


def fault_target(name: str, fault: str) -> str | None:
    """The node a fault lands on (for analysis only, never shown to raters or judges)."""
    spec = _SPECS[name]
    if fault == "none":
        return None
    if fault == "missing_exit":
        return spec["missing_exit"]
    return spec[fault][0]


def build(name: str, fault: str, language: str, *, model: str = "", base_url: str = "", llm_key: str = "",
          temperature: float = 0.3) -> dict:
    """A GraphAgent config dict. Fresh copy on every call."""
    if fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    if language not in LANGUAGE_STYLE:
        raise ValueError(f"unknown language {language!r}")
    spec = copy.deepcopy(_SPECS[name])
    nodes = _healthy_nodes(spec)
    _inject(nodes, spec, fault)
    return {
        "agent_information": f"{spec['info']} {LANGUAGE_STYLE[language]} {_COMMON_RULES}",
        "current_node_id": "greet",
        "provider": "custom",
        "model": model,
        "base_url": base_url,
        "llm_key": llm_key,
        "turn_based_conversation": True,
        "temperature": temperature,
        "nodes": nodes,
    }
