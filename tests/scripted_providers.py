"""Offline stand-in for the model, tests only. Plays the callees by reading the facts in
their persona prompt and interprets replies with keyword rules, always quoting the
reply verbatim. It checks the state machine given correct understanding; how well
real models understand is what a live run measures."""
from __future__ import annotations

import json
import re

from dme.providers import Stats


def _fact(system: str, label: str) -> bool:
    m = re.search(re.escape(label) + r"[^:]*: (YES|NO)", system)
    return bool(m and m.group(1) == "YES")


def parse_interpret_prompt(prompt: str) -> tuple[str, str, str]:
    """(pending question, value format, reply) from the prompt calls.Conversation.interpret builds."""
    pending = re.search(r'Pending question the coordinator asked: "(.*?)"\n', prompt, re.S).group(1)
    fmt = re.search(r"Value format if answered: (.*)\n", prompt).group(1)
    reply = re.search(r'last CALLEE line: "(.*)"$', prompt, re.S).group(1)
    return pending, fmt, reply


class Scripted:
    """For unit tests of one call: callee replies come from a list, and classify(pending, reply)
    plays the interpreter by returning the Interpretation fields."""

    def __init__(self, replies, classify):
        self.replies, self.classify = list(replies), classify
        self.greeting = "Hello?"

    def reply(self, llm, turns):
        return self.replies.pop(0) if self.replies else "Okay."

    def text(self, *a, **k):
        raise AssertionError("callee replies come from reply(), not the model")

    def json(self, role, system, prompt, schema, **k):
        pending, _, reply = parse_interpret_prompt(prompt)
        return schema(**self.classify(pending, reply))


class ScriptedProviders:
    def __init__(self):
        self.stats = Stats()

    def save(self):
        pass

    # ---------------- callees ----------------
    def text(self, role, system, messages, max_tokens=300):
        self.stats.requests += 1
        said = messages[-1]["content"].lower()
        if "medical equipment supplier" in system:
            return self._supplier(system, said)
        if "Sunrise Family Medicine" in system:
            return self._pcp(system, said)
        return self._patient(system, said)

    def _supplier(self, s, q):
        days = re.search(r"about (\d+) days", s).group(1)
        if "referral" in q and "still set" in q:
            return "Yes, we got the referral and we're ready to go."
        if "earliest you can deliver" in q:
            return f"We can bring it out in {days} days."
        if "accepting new original medicare" in q:
            return "Yes, we are." if _fact(s, "Accepting new Original Medicare") else "No, we're not taking new Medicare patients right now."
        if "k0001" in q:
            return "Yes, we have one in stock." if _fact(s, "Standard manual wheelchair") else "No, it's backordered."
        if "60625" in q:
            return "Yes, we cover that area." if _fact(s, "Deliver to ZIP") else "No, that's outside our area."
        if "how many days" in q:
            return f"About {days} days."
        if "will you take" in q:
            return "Yes, send it over." if _fact(s, "Willing to take") else "No, sorry, we can't."
        return "Okay."

    def _pcp(self, s, q):
        if "If the caller points out an error" in s:
            return "Oh, sorry about that, yes I'll fix it and fax it back tomorrow."
        if "take a message" in s:
            return "Okay, I'll pass it on to the doctor." if "signed and sent" in q else "Mm-hm, I'll pass it on."
        if "nothing in the system" in s:
            if "medical assistant directly" in q:
                return "That's Priya, Dr. Chen's medical assistant, extension 214."
            return "I don't have anything here for her, we never got it." if "signed and sent" in q else "Okay."
        if "signature queue" in s:
            return "It's still waiting for Dr. Chen's signature, sorry." if "signed and sent" in q else "That's me, Priya."
        if "faxed to the caller already" in s:
            return "We sent it over already." if "signed and sent" in q else "That's me, Priya."
        if "signed and sent" in q:
            return "It's with Dr. Chen for signature, it should go out tomorrow."
        return "That's me, Priya." if "who is handling" in q else "Will do."

    def _patient(self, s, q):
        if "date of birth" in q:
            return "Yes, this is she. April twelfth, nineteen fifty-four."
        if "any questions" in q or "anything else" in q:
            return "No, thank you."
        if "each month" in q:
            return "About 30 dollars a month."
        if "arrive" in q:
            return "Yes, it came this morning and it works fine."
        return "Okay."

    # ---------------- understanding ----------------
    def json(self, role, system, prompt, schema, max_tokens=1200):
        self.stats.requests += 1
        if role == "extract":
            return schema.model_validate(self._extract(prompt))
        q, fmt, reply = parse_interpret_prompt(prompt)
        q = q.lower()
        r = reply.lower()
        if "hold" in r or "transfer" in r:
            return schema(intent="transfer")
        if '"yes" or "no"' in fmt:
            neg = re.search(r"\b(no|not|don't|can't|sorry)\b", r) and not r.startswith("yes")
            return schema(intent="answer", value="no" if neg else "yes", quote=reply)
        if fmt.startswith("a whole number"):
            m = re.search(r"\d+", r)
            return schema(intent="answer", value=m.group(), quote=reply) if m else schema(intent="hedge")
        if "question_type" in prompt or '"none"' in fmt:
            return schema(intent="answer", value="none", quote=reply)
        if fmt.startswith("exactly one of"):
            v = ("not_received" if "never got" in r or "don't have anything" in r else
                 "sent" if "sent it" in r else "in_progress")
            return schema(intent="answer", value=v, quote=reply)
        if "date of birth" in q:
            return schema(intent="answer", value=reply, quote=reply)
        m = re.search(r"\b(Priya|Dana|Marcus)\b", reply)
        return schema(intent="answer", value=m.group(), quote=m.group()) if m else schema(intent="hedge")

    def _extract(self, prompt):
        doc = prompt

        def grab(pat):
            m = re.search(pat, doc)
            return {"value": m.group(1).strip(), "quote": m.group(0).strip()} if m else {"value": None, "quote": None}

        order_date = grab(r"Order date: (\d\d/\d\d/\d{4})")
        if order_date["value"]:
            mm, dd, yy = order_date["value"].split("/")
            order_date["value"] = f"{yy}-{mm}-{dd}"
        signed = grab(r"Practitioner signature: (/s/ [^(]+)")
        if signed["value"]:
            signed["value"] = "yes"
        return {
            "beneficiary_name": grab(r"Beneficiary: ([A-Za-z ]+?)\s{2,}"),
            "order_date": order_date,
            "item_description": grab(r"Item: (.+?)\s{2,}"),
            "hcpcs_code": grab(r"HCPCS: (\w+)"),
            "quantity": grab(r"Quantity: (\d+)"),
            "practitioner_name": grab(r"Ordering practitioner: ([^,]+, MD)"),
            "practitioner_npi": grab(r"NPI: (\d+)"),
            "signed": signed,
        }
