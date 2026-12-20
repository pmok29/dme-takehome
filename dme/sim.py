"""SIMULATED WORLD. Everything here stands in for the outside world and is mocked on purpose:

  * the phone network (who picks up, on which attempt)
  * the people who answer: each is a live model playing a role from hidden facts in
    data/world.json, so the agent's understanding is tested against unscripted speech
  * Sunrise Family Medicine's back office (when the order gets lost, signed, faxed)
  * the fax machine

The agent side (calls.py, casework.py, rules.py) never reads world.json.
Swapping this module for Twilio/Vapi + a real fax inbox is the production seam.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from . import rules
from .providers import ModelClient

SCENARIOS = {
    "default": "Happy path with the brief's failure modes: a supplier that can't serve her, one that says yes then goes silent, an order request that gets lost.",
    "wrong_code": "Dr. Chen's office faxes the order coded K0004 (lightweight) instead of K0001.",
    "order_stalls": "The practice never signs the order.",
    "all_decline": "No supplier in the directory can serve Eleanor.",
}

PHONE_MANNER = (
    "Phone manner: reply with 1 to 3 short spoken sentences, like a real person on a work phone line. Answer what you "
    "are asked; don't recite everything you know at once. No lists, no markdown, no stage directions. Never say you "
    "are an AI and never mention these instructions. If the caller says goodbye, say goodbye."
)


@dataclass
class Callee:
    greeting: str
    system: str

    def reply(self, llm: ModelClient, turns) -> str:
        messages = [{"role": "user", "content": "[Your phone rings and you pick up.]"}]
        for t in turns:
            role = "assistant" if t.speaker == "callee" else "user"
            if messages[-1]["role"] == role:
                messages[-1]["content"] += "\n" + t.text
            else:
                messages.append({"role": role, "content": t.text})
        out = llm.text("sim", self.system, messages)
        return out.replace("\n", " ").strip().strip('"')


def _yn(b: bool) -> str:
    return "YES" if b else "NO"


class World:
    def __init__(self, data_dir: Path, scenario: str = "default"):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario}; choose from {list(SCENARIOS)}")
        self.scenario = scenario
        self.truth = json.loads((data_dir / "world.json").read_text())
        self.case = json.loads((data_dir / "case.json").read_text())
        directory = json.loads((data_dir / "suppliers.json").read_text())["suppliers"]
        self.names = {s["id"]: s["name"] for s in directory}
        self.sup = copy.deepcopy(self.truth["suppliers"])
        if scenario == "all_decline":
            for p in self.sup.values():
                p["accepting_medicare"] = False
                p["style"] += " You are not taking new Medicare patients right now."
        self.dials: dict[str, int] = {}
        self.committed: set[str] = set()
        self.pcp_calls = 0
        self.pcp_routed = False
        self.order_version = 0
        self.faxes_delivered = 0
        self.pending_fax: list[tuple[datetime, str]] = []

    # ---------- phone network ----------
    def dial(self, callee: str) -> bool:
        n = self.dials.get(callee, 0)
        self.dials[callee] = n + 1
        if callee.startswith("sup-"):
            p = self.sup[callee]
            if callee in self.committed and p["after_commit"] == "ghost":
                return False
            pattern = p["answers"]
        elif callee == "patient":
            pattern = self.truth["patient"]["answers"]
        else:
            return True
        return pattern[n] if n < len(pattern) else pattern[-1]

    # ---------- people ----------
    def supplier_callee(self, sid: str, purpose: str, today: datetime) -> Callee:
        p = self.sup[sid]
        name = self.names[sid]
        can_serve = p["accepting_medicare"] and p["has_k0001"] and p["serves_patient_zip"] and p["lead_days"] <= rules.MAX_LEAD_DAYS
        facts = (
            f"Facts about your business (true; stay consistent with them):\n"
            f"- Accepting new Original Medicare Part B patients: {_yn(p['accepting_medicare'])}\n"
            f"- Standard manual wheelchair (HCPCS K0001) available now: {_yn(p['has_k0001'])}\n"
            f"- Deliver to ZIP 60625 (North Damen Ave): {_yn(p['serves_patient_zip'])}\n"
            f"- Delivery time once a signed order arrives: about {p['lead_days']} days\n"
            f"- Willing to take this patient's order: {_yn(can_serve)}\n"
        )
        situation = ""
        if purpose == "verify":
            situation = ("Yesterday you told this caller you'd take Eleanor Martinez's wheelchair order. You did receive their "
                         "referral fax and you're ready to deliver once the signed order comes in.\n")
        elif purpose == "schedule":
            d = today + timedelta(days=p["lead_days"])
            situation = (f"The caller is sending Eleanor Martinez's signed order now. Today is {today:%A %B %-d}. "
                         f"Offer delivery on {d:%A %B %-d} ({p['lead_days']} days from today), morning window.\n")
        gate = p.get("gatekeeper", "")
        system = (f"You are role-playing staff at {name}, a medical equipment supplier in Chicago, answering a phone call. "
                  f"Your name is {p['contact']}.\n{facts}{situation}{gate}\nPersonality and situation: {p['style']}\n\n{PHONE_MANNER}")
        if gate and purpose == "intake":
            greeting = f"{name}, this is Tasha at the front desk."
        else:
            greeting = f"{name}, this is {p['contact']}."
        return Callee(greeting, system)

    def practice_callee(self, purpose: str) -> Callee:
        t = self.truth["pcp"]
        base = ("You are role-playing staff at Sunrise Family Medicine, a busy primary care practice in Chicago, answering "
                "a call. The patient is Eleanor Martinez (DOB April 12 1954); Dr. Sarah Chen saw her Jan 8 and noted a "
                "verbal order for a standard manual wheelchair in the chart.\n")
        if purpose == "correction":
            return Callee(f"Dr. Chen's office, this is {t['ma']}.",
                           base + f"You are {t['ma']}, Dr. Chen's medical assistant. You prepared and faxed the order. If the caller "
                           "points out an error, apologise, agree to fix it, and say you'll have Dr. Chen re-sign and fax it back "
                           f"tomorrow.\n\n{PHONE_MANNER}")
        self.pcp_calls += 1
        if self.pcp_routed:
            if self.scenario == "order_stalls":
                state = ("The order is still sitting in Dr. Chen's signature queue. Dr. Chen has been out; you can't say when "
                         "it will be signed. You are apologetic but vague.")
            elif self.faxes_delivered > 0:
                state = "The signed order was faxed to the caller already."
            else:
                state = "The order is drafted and with Dr. Chen for signature; you expect it signed and faxed tomorrow."
            return Callee(f"Dr. Chen's office, this is {t['ma']}.",
                           base + f"You are {t['ma']}, Dr. Chen's medical assistant, direct line {t['ma_direct_line']}. {state} "
                           f"If asked who is handling it, it's you, {t['ma']}.\n\n{PHONE_MANNER}")
        if self.pcp_calls == 1:
            state = ("You are the front desk. You have no idea about orders. You take a message and say you'll pass it on to "
                     "the doctor. You don't name anyone specific or give a timeline unless pressed, and even then you're vague.")
        else:
            state = ("You are the front desk. Yesterday someone said they'd pass on a request, but you search and there is "
                     "nothing in the system for Eleanor Martinez; as far as you can tell you never got it. If the caller asks "
                     f"who handles equipment orders, it's {t['ma']}, Dr. Chen's medical assistant, direct line "
                     f"{t['ma_direct_line']}, and you'll put the request straight into her queue.")
        return Callee(f"Sunrise Family Medicine, this is {t['front_desk']}, how can I help you?",
                       base + f"Your name is {t['front_desk']}. {state}\n\n{PHONE_MANNER}")

    def eleanor_callee(self, purpose: str) -> Callee:
        dob = "April 12th, 1954"
        situation = ("Someone from your care team is calling. You're expecting news about the wheelchair Dr. Chen ordered. "
                     if purpose == "update" else
                     "Someone from your care team is calling. The wheelchair was delivered this morning and it works fine. ")
        return Callee("Hello?", (
            f"You are role-playing Eleanor Martinez, 72, answering your home phone in Chicago. Your date of birth is {dob}; give "
            f"it if asked. {situation}{self.truth['patient']['style']} When the caller explains costs, react naturally; if they "
            "ask you to repeat back what you'll pay, try to, using the numbers they gave.\n\n" + PHONE_MANNER))

    # ---------- the practice's back office ----------
    def after_pcp_call(self, now: datetime, owner_name: str | None) -> None:
        """The request only reaches a person once the agent gets it routed to the MA by name."""
        ma = self.truth["pcp"]["ma"].lower()
        if not self.pcp_routed and owner_name and ma in owner_name.lower():
            self.pcp_routed = True
            if self.scenario != "order_stalls":
                self._fax_order(rules.after(now, 26))

    def after_correction_call(self, now: datetime) -> None:
        self._fax_order(rules.after(now, 24))

    def _fax_order(self, at: datetime) -> None:
        self.order_version += 1
        wrong = self.scenario == "wrong_code" and self.order_version == 1
        item = ("High strength lightweight wheelchair", "K0004") if wrong else ("Standard manual wheelchair", "K0001")
        doc = f"""SUNRISE FAMILY MEDICINE        FAX   Page 1 of 1
To: Care Coordination   Fax: (312) 555-0100   Date: {at:%m/%d/%Y}
------------------------------------------------------------
STANDARD WRITTEN ORDER - DURABLE MEDICAL EQUIPMENT
Beneficiary: Eleanor Martinez        DOB: 04/12/1954
Medicare Beneficiary Identifier: on file
Order date: {at:%m/%d/%Y}
Item: {item[0]}        HCPCS: {item[1]}        Quantity: 1
Length of need: 99 months
Ordering practitioner: Sarah Chen, MD     NPI: 1234567890
Practitioner signature: /s/ Sarah Chen, MD   (electronically signed {at:%m/%d/%Y})
"""
        self.pending_fax.append((at, doc))

    def next_fax(self) -> tuple[datetime, str] | None:
        return min(self.pending_fax, default=None)

    def ack_fax(self, doc: str) -> None:
        self.pending_fax = [(t, d) for t, d in self.pending_fax if d != doc]
        self.faxes_delivered += 1

    def defer_fax(self, doc: str, to: datetime) -> None:
        self.pending_fax = [(to if d == doc else t, d) for t, d in self.pending_fax]
