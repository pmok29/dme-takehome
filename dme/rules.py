"""Every decision in the system, as plain code. No model calls, no I/O.

The model's job ends at "what did they say, and where exactly did they say it".
Whether a supplier can serve Eleanor, whether an order is billable, how long silence
is tolerated, what she owes, and when a human is needed are all decided here.
rules.py must never import providers.py; tests/test_grounding.py::test_boundaries checks that.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

# ---------------- timers (hours unless noted) ----------------
NO_ANSWER_RETRY_H = 3
MAX_DIAL_ATTEMPTS = 3            # per supplier, before we call them unreachable
CALLBACK_AFTER_H = 24            # supplier hedged on a must-have fact
MAX_HEDGE_CALLBACKS = 1
VERIFY_COMMIT_AFTER_H = 24       # a "yes" is checked the next day
SILENCE_TRIPWIRE_H = 48          # unconfirmed "yes" is written off after this
PCP_FOLLOWUP_H = 24
ORDER_DEADLINE_DAYS = 7          # calendar days without a valid order -> human
MAX_ORDER_CORRECTIONS = 1
PATIENT_RETRY_H = 4
PATIENT_MAX_ATTEMPTS = 3
WAVE_SIZE = 2                    # suppliers dialled per round
MAX_LEAD_DAYS = 14

BUSINESS_START, BUSINESS_END = 9, 17


def business_time(t: datetime) -> datetime:
    """Earliest moment at or after t when offices answer phones (Mon-Fri, 9-17)."""
    if t.hour >= BUSINESS_END:
        t = (t + timedelta(days=1)).replace(hour=BUSINESS_START, minute=0, second=0)
    elif t.hour < BUSINESS_START:
        t = t.replace(hour=BUSINESS_START, minute=0, second=0)
    while t.weekday() >= 5:
        t = (t + timedelta(days=1)).replace(hour=BUSINESS_START, minute=0, second=0)
    return t


def after(t: datetime, hours: float) -> datetime:
    return business_time(t + timedelta(hours=hours))


# ---------------- supplier ranking ----------------
def km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def supplier_zip(address: str) -> str:
    return address.strip()[-5:]


def by_distance(suppliers: list[dict], patient_zip: str, centroids: dict) -> list[tuple[dict, float]]:
    """Distance is the only signal the sparse directory supports. Ties keep directory order."""
    home = centroids[patient_zip]
    ranked = [(s, km(home, centroids[supplier_zip(s["address"])])) for s in suppliers]
    return sorted(ranked, key=lambda x: x[1])


# ---------------- supplier assessment ----------------
SUPPLIER_FACTS = ("accepting_medicare", "has_k0001", "serves_area", "lead_days", "will_take_order")


@dataclass
class Assessment:
    verdict: str              # "reject" | "commit" | "callback"
    reason: str
    missing: list[str] = field(default_factory=list)


def judge_supplier(facts: dict) -> Assessment:
    """facts holds only grounded answers; an unknown fact is absent or None."""
    if facts.get("accepting_medicare") is False:
        return Assessment("reject", "Not accepting new Original Medicare patients.")
    if facts.get("has_k0001") is False:
        return Assessment("reject", "No standard manual wheelchair (K0001) available.")
    if facts.get("serves_area") is False:
        return Assessment("reject", "Does not deliver to the patient's ZIP.")
    lead = facts.get("lead_days")
    if lead is not None and lead > MAX_LEAD_DAYS:
        return Assessment("reject", f"Lead time {lead} days exceeds the {MAX_LEAD_DAYS}-day limit.")
    if facts.get("will_take_order") is False:
        return Assessment("reject", "Declined to take the order.")
    missing = [f for f in SUPPLIER_FACTS if facts.get(f) is None]
    if missing:
        return Assessment("callback", "Could not confirm: " + ", ".join(missing), missing)
    return Assessment("commit", f"Meets every requirement; delivery in about {lead} days.")


# ---------------- written order (Standard Written Order) ----------------
EQUIPMENT_SPECS = {
    # code: words the description must contain, words it must not
    "K0001": ({"standard", "wheelchair"}, {"lightweight", "power", "heavy duty", "hemi", "tilt", "reclining", "scooter"}),
}


def parse_date(s) -> date | None:
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(str(s).strip(), fmt).date()
        except (TypeError, ValueError):
            pass
    return None


@dataclass
class OrderCheck:
    valid: bool
    problems: list[str]


def check_written_order(order: dict, case: dict) -> OrderCheck:
    """order holds fields extracted from the faxed SWO, each already checked against the
    document text. The elements follow 42 CFR 410.38(d)(1); verify the list against the
    current CMS page before relying on it in production."""
    p: list[str] = []
    want_code = case["equipment"]["hcpcs"]
    name = (order.get("beneficiary_name") or "").lower()
    if not name or case["patient"]["name"].split()[-1].lower() not in name:
        p.append(f"Beneficiary name missing or wrong ({order.get('beneficiary_name')!r}).")
    order_date = parse_date(order.get("order_date"))
    if not order.get("order_date"):
        p.append("Order date missing.")
    elif order_date is None:
        p.append(f"Order date {order['order_date']!r} is unreadable.")
    elif order_date < date.fromisoformat(case["status_at_intake"]["pcp_visit_date"]):
        p.append(f"Order date {order_date} is before the visit.")
    code = (order.get("hcpcs_code") or "").upper().strip()
    if code != want_code:
        p.append(f"Billing code is {code or 'missing'}, expected {want_code}.")
    desc = (order.get("item_description") or "").lower()
    must, must_not = EQUIPMENT_SPECS[want_code]
    if not desc:
        p.append("Item description missing.")
    else:
        if not all(w in desc for w in must):
            p.append(f"Description {desc!r} does not describe a standard manual wheelchair.")
        bad = sorted(w for w in must_not if w in desc)
        if bad:
            p.append(f"Description says {', '.join(bad)}; that is a different item than {want_code}.")
    if order.get("quantity") not in (1, "1"):
        p.append(f"Quantity is {order.get('quantity')!r}, expected 1.")
    if not order.get("practitioner_name") and not order.get("practitioner_npi"):
        p.append("Ordering practitioner name/NPI missing.")
    if order.get("practitioner_name") and case["pcp"]["physician"].split()[-1].lower() not in order["practitioner_name"].lower():
        p.append(f"Ordering practitioner {order['practitioner_name']!r} is not {case['pcp']['physician']}.")
    if order.get("signed") is not True:
        p.append("Not signed by the practitioner.")
    return OrderCheck(not p, p)


# ---------------- what Eleanor owes ----------------
# PLACEHOLDERS, not real figures: replace with the current Part B deductible and the
# DMEPOS fee schedule amount for K0001 in Illinois before quoting to anyone.
PART_B_DEDUCTIBLE = 283.00
K0001_MONTHLY_RENTAL_ALLOWED = 30.00
CAPPED_RENTAL_MONTHS = 13


@dataclass
class Cost:
    start_amount: float     # what she pays each month while the deductible is being met
    start_months: int
    then_amount: float      # 20% of the rental once the deductible is met
    months: int
    total: float
    note: str


def patient_cost(deductible_met: float = 0.0) -> Cost:
    """Standard wheelchairs are a capped-rental item: Medicare pays 80% of the allowed
    monthly rental after the Part B deductible, for up to 13 months, then she owns it.
    No Medigap, so the deductible and the 20% fall on her. Worked out month by month
    because the deductible can take several months of rental to use up. Assumes none of
    the deductible is met yet and ignores the calendar-year reset; both are conservative."""
    remaining = max(PART_B_DEDUCTIBLE - deductible_met, 0.0)
    m = K0001_MONTHLY_RENTAL_ALLOWED
    pays = []
    for _ in range(CAPPED_RENTAL_MONTHS):
        towards_deductible = min(m, remaining)
        remaining -= towards_deductible
        pays.append(round(towards_deductible + 0.2 * (m - towards_deductible), 2))
    start_months = next((i for i, x in enumerate(pays) if x != pays[0]), len(pays))
    return Cost(pays[0], start_months, round(0.2 * m, 2), CAPPED_RENTAL_MONTHS, round(sum(pays), 2),
                "PLACEHOLDER amounts; logic is deductible first, then 20% of the allowed rental, month by month.")


# ---------------- what may be said on a call ----------------
# Minimum necessary: each callee type hears only what it needs.
def referral(case: dict, supplier_name: str, today: str) -> str:
    """The referral fax to the one supplier that agreed to take the order. The only place her
    Medicare number goes: screening calls never carry it (minimum necessary)."""
    p, cov, eq, pcp = case["patient"], case["coverage"], case["equipment"], case["pcp"]
    return (f"REFERRAL - DURABLE MEDICAL EQUIPMENT        Date: {today}\n"
            f"To: {supplier_name}\nFrom: Care Coordination, fax {case['our_fax']}\n\n"
            f"Patient: {p['name']}   DOB: {p['dob']}\nAddress: {p['address']}   Phone: {p['phone']}\n"
            f"Coverage: {cov['plan']}, no supplemental plan   Medicare number (MBI): {cov['medicare_number']}\n"
            f"Item: {eq['description']} ({eq['hcpcs']}), quantity 1\n"
            f"Ordering practitioner: {pcp['physician']}, {pcp['practice']}, {pcp['phone']}\n"
            "The signed standard written order will follow from the practice or from us.\n")


DISCLOSE = {
    "supplier": {"patient_name", "zip", "insurance", "equipment", "pcp", "order_status"},
    "pcp": {"patient_name", "dob", "insurance", "equipment", "visit_date", "our_fax"},
    "patient": set(),  # nothing until identity is verified; see calls.patient_update
}
# Never said on any call, whatever is unlocked: these go only on paper (her Medicare number: the referral).
NEVER_BY_PHONE = {"member_id"}


MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
MONTH_ABBR = {m[:3]: i for i, m in enumerate(MONTHS, 1)} | {"sept": 9}

_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
        "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
        "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30}
_WORD = {w: i for i, w in enumerate(_UNITS)} | _ORD


def spoken_numbers(text: str) -> list[int]:
    """Numbers in the order they were said, written or spoken:
    "4/12/1954" -> [4, 12, 1954]; "twelfth, nineteen fifty-four" -> [12, 1954]."""
    out: list[tuple[int, bool]] = []          # (value, is_ordinal); ordinals are days, never part of a year
    tens = None

    def flush():
        nonlocal tens
        if tens is not None:
            out.append((tens, False))
            tens = None

    for tok in re.findall(r"\d+|[a-z]+", text.lower().replace("-", " ")):
        if tok in _TENS:
            flush()
            tens = _TENS[tok]
        elif tok.isdigit():
            flush()
            out.append((int(tok), False))
        elif tok in _WORD:
            v, ordinal = _WORD[tok], tok in _ORD
            if tens is not None and v < 10:
                out.append((tens + v, ordinal))   # "fifty four", "twenty first"
                tens = None
            else:
                flush()
                out.append((v, ordinal))
        else:
            flush()
    flush()
    # "nineteen fifty four" -> 1954: join the right-most spoken century with the number after it
    for i in range(len(out) - 2, -1, -1):
        (a, a_ord), (b, b_ord) = out[i], out[i + 1]
        if a in (19, 20) and not a_ord and not b_ord and b < 100:
            out[i : i + 2] = [(a * 100 + b, False)]
            break
    return [v for v, _ in out]


def identity_matches(said_dob: str | None, case: dict) -> bool:
    """Checks the words the person actually said, written or spoken: 1954-04-12, 4/12/1954, 04-12-54,
    04121954, "April 12th 1954", "April twelfth, nineteen fifty-four", "four twelve fifty-four".
    Compares month, day and year as numbers; anything ambiguous fails closed."""
    if not said_dob:
        return False
    y, m, d = (int(x) for x in case["patient"]["dob"].split("-"))
    s = said_dob.lower()
    year_ok = lambda v: v == y or v == y % 100
    month = re.search(r"\b(" + "|".join(MONTHS + list(MONTH_ABBR)) + r")\b", s)
    if month:
        word = month.group(1)
        named = MONTHS.index(word) + 1 if word in MONTHS else MONTH_ABBR[word]
        nums = spoken_numbers(s[month.end():])[:2]  # what follows the month: day, then year; later chatter ignored
        return named == m and len(nums) == 2 and nums[0] == d and year_ok(nums[1])
    nums = spoken_numbers(s)
    if len(nums) == 3:
        return (nums[0] == m and nums[1] == d and year_ok(nums[2])) or (nums[0] == y and nums[1] == m and nums[2] == d)
    if len(nums) == 1 and len(str(nums[0])) in (7, 8):
        t = f"{nums[0]:08d}"
        return (int(t[:2]) == m and int(t[2:4]) == d and int(t[4:]) == y) or (int(t[:4]) == y and int(t[4:6]) == m and int(t[6:]) == d)
    return False


# ---------------- escalation ----------------
@dataclass
class Handoff:
    trigger: str
    ask: str          # the one thing a human must do
    contact: str      # who to call, with a number


def escalation_for(trigger: str, case: dict, detail: str = "") -> Handoff:
    pcp = case["pcp"]
    asks = {
        "no_supplier": ("Every supplier in range was ruled out or unreachable. Widen the search radius or call the DME MAC for referrals.",
                        "Supplier directory, see table"),
        "order_stalled": (f"No valid written order after {ORDER_DEADLINE_DAYS} days. Call {pcp['practice']} and ask for Dr. Chen directly.",
                          f"{pcp['practice']} {pcp['phone']}"),
        "order_wrong_twice": ("The written order came back wrong after a correction request. Call the practice and walk the MA through the K0001 order line by line.",
                              f"{pcp['practice']} {pcp['phone']}"),
        "patient_unreachable": (f"Could not reach Eleanor after {PATIENT_MAX_ATTEMPTS} attempts. Try her emergency contact or send a letter.",
                                f"Eleanor Martinez {case['patient']['phone']}"),
        "delivery_failed": ("Eleanor says the wheelchair did not arrive (or isn't working). Call the supplier for the delivery status, then call her back.",
                            "Supplier, see table"),
        "supplier_unresponsive": ("The confirmed supplier stopped answering before a delivery date was set, and no other supplier is lined up.",
                                  "Supplier directory, see table"),
        "identity_failed": ("Whoever answered Eleanor's phone could not confirm her date of birth. Nothing was disclosed. Call back and verify.",
                            f"Eleanor Martinez {case['patient']['phone']}"),
        "llm_down": ("Model providers failed repeatedly. The run stopped; the brief and events.jsonl show exactly where. Rerun when providers recover (resume-from-log is on the next-steps list).",
                     "On-call engineer"),
    }
    ask, contact = asks[trigger]
    return Handoff(trigger, ask + (f" ({detail})" if detail else ""), contact)
