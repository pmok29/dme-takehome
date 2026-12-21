"""Phone calls: what our agent says, and how it understands the answers.

Design (borrowed from how Infinitus constrains its voice agents):
  * Our agent never generates free text. Every line it says is an approved template
    chosen by code. It cannot improvise a promise, a price, or a patient's details.
  * The model's job is to understand the other side: one small request per reply,
    returning intent + value + the exact quote that states the value.
  * Code then checks that the quote really appears in what was said. A value with no
    matching quote is thrown away and treated as "unknown". Unknown costs a callback;
    a made-up fact costs a week and a denied claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Literal, Optional

from pydantic import BaseModel

from . import rules
from .providers import ModelClient

MAX_AGENT_LINES = 14
AGENT = "Alex"
INTRO = f"Hi, this is {AGENT}, a care coordinator calling on behalf of a Medicare patient who needs a standard manual wheelchair. "


# ---------------- understanding a reply ----------------
class Interpretation(BaseModel):
    intent: Literal["answer", "hedge", "transfer", "question", "refuse", "goodbye", "other"]
    value: Optional[str] = None
    quote: Optional[str] = None
    asked_about: Optional[str] = None
    also_asked: Optional[str] = None


TOPIC_MEANING = {
    "patient_name": "who the patient is", "dob": "her date of birth", "zip": "where she lives",
    "insurance": "her insurance", "equipment": "what item is needed", "pcp": "who her doctor is",
    "visit_date": "when she was seen", "our_fax": "our fax number",
    "order_status": "whether the signed order is ready or when it will be sent",
    "member_id": "her Medicare number, member ID or policy number",
    "anything_else": "whether there is anything else to add, or an offer to take a message",
}

TOPICS = {
    "patient_name": "The patient is Eleanor Martinez.",
    "dob": "Her date of birth is April 12th, 1954.",
    "zip": "She lives in ZIP code 60625, on North Damen Avenue.",
    "insurance": "She has Original Medicare Part B, with no supplemental plan.",
    "equipment": "It's a standard manual wheelchair, HCPCS code K0001.",
    "pcp": "Her doctor is Dr. Sarah Chen at Sunrise Family Medicine.",
    "visit_date": "Dr. Chen saw her on Friday, January 8th.",
    "our_fax": "Our fax number is 312-555-0100.",
    "order_status": "The signed order isn't ready yet. We expect it from Dr. Chen in the next few days and will fax it the moment we have it.",
}

# Approved replies for things we never give out by phone; anything else not allowed gets NOT_BY_PHONE.
NOT_BY_PHONE = "I'm not able to share that over the phone, but it will be on the paperwork."
DEFLECT = {
    "member_id": "We'll send her Medicare number with the referral once you're taking the order; I don't give it out over the phone.",
    "anything_else": "No, that's everything, thank you.",
}

INTERPRET_SYSTEM = """You read one reply in a phone call placed by a care coordinator and report what the other person said. You do not make decisions and you never fill gaps.

Fields:
- intent: "answer" if the reply answers the pending question, including a clear no. "hedge" if they are unsure, need to check, say probably/I think/maybe, or don't actually answer. "transfer" if they put the caller on hold or hand the call to someone else. "question" if instead of answering they ask the caller for information. "refuse" if they won't discuss it. "goodbye" if they are ending the call. "other" for anything else (for example a greeting after a transfer).
- value: only when intent is "answer", in the format requested below; otherwise null.
- quote: only when intent is "answer": the exact words from the reply that state the answer, copied verbatim. If no exact words state it, the intent is "hedge", not "answer".
- asked_about: only when intent is "question": one of {topics}, or "other".
- also_asked: when the reply answers the question AND also asks the caller something (or asks them to hold), the intent is still "answer"; put the topic of their question here, one of the topics above or "other". Otherwise null."""


@dataclass
class Question:
    key: str
    text: str
    kind: Literal["bool", "int", "text", "enum"]
    options: tuple[str, ...] = ()
    hint: str = ""
    short: str = ""            # the bare question, for re-asks and after a transfer
    tentative_ok: bool = False  # "I think you said..." counts as an answer (teach-back)

    def value_format(self) -> str:
        if self.kind == "bool":
            return '"yes" or "no"'
        if self.kind == "int":
            return "a whole number as digits" + (f" ({self.hint})" if self.hint else "")
        if self.kind == "enum":
            return "exactly one of " + ", ".join(f'"{o}"' for o in self.options) + (f" ({self.hint})" if self.hint else "")
        return "a short string" + (f" ({self.hint})" if self.hint else "")

    def coerce(self, v: Optional[str]):
        if v is None:
            return None
        s = str(v).strip().lower()
        if self.kind == "bool":
            return True if s in ("yes", "true") else False if s in ("no", "false") else None
        if self.kind == "int":
            m = re.search(r"\d+", s)
            return int(m.group()) if m else None
        if self.kind == "enum":
            return s if s in self.options else None
        return str(v).strip() or None


@dataclass
class Answer:
    value: object = None
    quote: Optional[str] = None
    status: str = "unknown"  # grounded | unknown | ungrounded


def _flatten(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def grounded(quote: Optional[str], said: str) -> bool:
    """The anti-fabrication check, in code: the quote must appear, as whole words, in what was actually said."""
    q = _flatten(quote or "")
    return bool(q) and f" {q} " in f" {_flatten(said)} "


# Spoken durations that back a day count without stating the number itself.
DURATION_WORDS = ("a week", "a couple", "few", "next", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday")


def value_supported(q: "Question", value, quote: str) -> bool:
    """The quote must also back the value, not just exist: a real quote saying K0004 can't support K0001."""
    nq = f" {_flatten(quote)} "
    if q.kind == "int":
        said = rules.spoken_numbers(quote)
        in_weeks = " week" in nq and value % 7 == 0 and value // 7 in said  # "two weeks" backs 14 days
        return value in said or in_weeks or any(f" {w} " in nq for w in DURATION_WORDS)
    if q.kind == "text" and q.key == "owner":
        return f" {_flatten(str(value)).split(' ')[0]} " in nq
    return True  # bool/enum: the quote is the evidence; a reviewer reads it in the brief


# ---------------- a call ----------------
@dataclass
class Utterance:
    speaker: str
    text: str


@dataclass
class Conversation:
    llm: ModelClient
    persona: "object"           # sim.Callee: .greeting, .reply(llm, turns)
    audience: str               # "supplier" | "pcp" | "patient"
    turns: list[Utterance] = field(default_factory=list)
    ended: bool = False
    agent_lines: int = 0
    unlocked: set[str] = field(default_factory=set)   # extra disclosures, e.g. after identity check
    pending: str = ""            # answer to something they asked, said before our next line
    discarded: list[dict] = field(default_factory=list)   # what the model claimed that the words didn't back
    told: dict[str, int] = field(default_factory=dict)    # how often each topic was asked for on this call
    gave_up: list[str] = field(default_factory=list)      # questions dropped because they kept asking us instead

    def __post_init__(self):
        self.turns.append(Utterance("callee", self.persona.greeting))

    @property
    def reintro(self) -> str:
        return INTRO if self.audience == "supplier" else ""

    @property
    def ungrounded(self) -> int:
        return len(self.discarded)

    def repeat_ok(self, topic: str, full: str, short: str | None = None) -> str | None:
        """The one repetition rule for every call: the first time a topic comes up say it in full, the
        second time once more firmly, after that return None so the caller moves on (or hands to a person)."""
        n = self.told[topic] = self.told.get(topic, 0) + 1
        if n == 1:
            return full
        if n == 2:
            return f"As I mentioned, {_lower_first(short or full)}"
        return None

    @staticmethod
    def _fmt(turns) -> str:
        return "\n".join(f"{'AGENT' if t.speaker == 'agent' else 'CALLEE'}: {t.text}" for t in turns)

    @property
    def transcript(self) -> str:
        return self._fmt(self.turns)

    def say(self, text: str) -> str:
        if self.pending:
            text, self.pending = f"{self.pending} {text}", ""
        self.turns.append(Utterance("agent", text))
        self.agent_lines += 1
        if self.agent_lines >= MAX_AGENT_LINES:
            self.ended = True
        reply = self.persona.reply(self.llm, self.turns)
        self.turns.append(Utterance("callee", reply))
        return reply

    def close(self, text: str) -> None:
        self.turns.append(Utterance("agent", text))
        self.ended = True

    def _disclose(self, topic: Optional[str]) -> str:
        allowed = rules.DISCLOSE[self.audience] | self.unlocked
        if topic in allowed and topic in TOPICS and topic not in rules.NEVER_BY_PHONE:
            return TOPICS[topic]
        return DEFLECT.get(topic or "", NOT_BY_PHONE)

    def interpret(self, q: Question, reply: str) -> Interpretation:
        system = INTERPRET_SYSTEM.format(topics="; ".join(f'"{k}" ({v})' for k, v in TOPIC_MEANING.items()))
        tentative = ("For this question, tentative wording such as 'I think you said...' still counts as an answer: "
                     "we are checking what they remember.\n") if q.tentative_ok else ""
        prompt = (
            f'Pending question the coordinator asked: "{q.text}"\n'
            f"Value format if answered: {q.value_format()}\n{tentative}\n"
            f"Recent call:\n{self._recent()}\n\n"
            f'The reply to interpret is the last CALLEE line: "{reply}"'
        )
        return self.llm.json("interpret", system, prompt, Interpretation)

    def _recent(self, n: int = 6) -> str:
        return self._fmt(self.turns[-n:])

    def ask(self, q: Question) -> Answer:
        if self.ended:
            return Answer()
        short = q.short or q.text
        reply = self.say(q.text)
        reasked, held = False, False
        since_question = reply
        for _ in range(5):
            it = self.interpret(q, reply)
            if it.intent == "answer":
                value = q.coerce(it.value)
                if value is not None and grounded(it.quote, since_question) and value_supported(q, value, it.quote):
                    if it.also_asked in TOPIC_MEANING:  # a side "other" is usually a pleasantry ("how can I help?"): no deflection
                        self.pending = self._disclose(it.also_asked)
                    return Answer(value, it.quote, "grounded")
                # model claimed an answer we cannot find in the words: discard it
                self.discarded.append({"question": q.key, "claimed_value": it.value, "claimed_quote": it.quote})
                it.intent = "hedge"
            if it.intent in ("refuse", "goodbye") or self.ended:
                self.ended = True
                return Answer()
            if it.intent == "transfer" and not held:
                held = True
                reply = self.say("Sure, I'll hold. Thank you.")
            elif it.intent in ("transfer", "other"):  # someone new picked up, or we're back from hold
                reply = self.say(self.reintro + short)
            elif it.intent == "question":
                topic = it.asked_about or "other"
                line = self.repeat_ok(topic, self._disclose(topic))
                if line and self.told[topic] == 1:
                    reply = self.say(f"{line} {short}")
                elif line:
                    reply = self.say(f"{line} For now I just need to know: {short}")
                else:
                    self.gave_up.append(q.key)
                    self.pending = "Understood, we'll leave that one for now."
                    return Answer()
            else:  # hedge
                if reasked:
                    return Answer()
                reasked = True
                reply = self.say(f"Sorry, just to confirm: {short}")
            since_question += " " + reply
            if self.ended:
                return Answer()
        return Answer()


def _lower_first(s: str) -> str:
    return s[0].lower() + s[1:] if s and not s.startswith("I ") and not s.startswith("I'") else s


# ---------------- call scripts ----------------
SUPPLIER_QUESTIONS = [
    Question("accepting_medicare", INTRO + "Are you currently accepting new Original Medicare Part B patients?", "bool",
             short="Are you currently accepting new Original Medicare Part B patients?"),
    Question("has_k0001", "Do you have a standard manual wheelchair, HCPCS code K0001, available now?", "bool",
             hint="a different chair type, or backordered, counts as no"),
    Question("serves_area", "Do you deliver to ZIP code 60625, near North Damen Avenue and Lawrence?", "bool"),
    Question("lead_days", "Once you have the signed order from her doctor, how many days until you could deliver?", "int",
             hint="number of days; convert weeks to days"),
    Question("will_take_order", "Great. If we fax you the referral today, will you take her order?", "bool"),
]


def supplier_intake(conv: Conversation) -> tuple[dict, dict]:
    facts, quotes = {}, {}
    for q in SUPPLIER_QUESTIONS:
        a = conv.ask(q)
        if a.status == "grounded":
            facts[q.key], quotes[q.key] = a.value, a.quote
        if conv.ended:
            break
        if rules.judge_supplier(facts).verdict == "reject":
            conv.close("Understood, thank you for letting me know. Have a good day.")
            break
    if not conv.ended:
        verdict = rules.judge_supplier(facts).verdict
        conv.close("Thank you. We'll fax the referral over today and I'll check in tomorrow. Goodbye."
                   if verdict == "commit" else "Thanks for your help. I'll call back to confirm the rest. Goodbye.")
    return facts, quotes


def supplier_verify(conv: Conversation) -> Answer:
    a = conv.ask(Question(
        "confirmed",
        f"Hi, this is {AGENT} following up on Eleanor Martinez's standard manual wheelchair. We faxed you the referral "
        "yesterday. Did you receive it, and are you still set to deliver once her signed order arrives?",
        "bool", hint="yes only if they confirm both"))
    if not conv.ended:
        conv.close("Perfect, thank you. Goodbye." if a.value else "Okay, thanks. Goodbye.")
    return a


def supplier_schedule(conv: Conversation, today: str) -> Answer:
    a = conv.ask(Question(
        "delivery_days",
        f"Hi, this is {AGENT} about Eleanor Martinez. Her signed order for a standard manual wheelchair, K0001, from "
        "Dr. Chen is complete and I'm faxing it to you now. What's the earliest you can deliver to her?",
        "int", hint=f"number of days from today, {today}, until the delivery date they give"))
    if not conv.ended:
        conv.close("Great, I'll let Eleanor know. Thank you. Goodbye.")
    return a


PCP_STATUS = Question(
    "order_status",
    f"Hi, this is {AGENT}, a care coordinator for Dr. Chen's patient Eleanor Martinez, date of birth April 12th, 1954. "
    "Dr. Chen saw her on January 8th and noted a verbal order for a standard manual wheelchair. I'm calling about the "
    "signed written order. Has it been signed and sent?",
    "enum", options=("sent", "in_progress", "not_received"),
    short="Has Eleanor Martinez's written order for the wheelchair been signed and sent?",
    hint='"in_progress" if they say it is being worked on or will be passed along; "not_received" if they have no record of a request')
PCP_OWNER = Question(
    "owner", "Who is handling it, so I can follow up with them directly?", "text",
    hint="the person's name, plus a direct line if given")
PCP_ROUTE = replace(PCP_OWNER, text="Could you get it to Dr. Chen's medical assistant directly? What's their name and best direct line?")


def pcp_status(conv: Conversation) -> tuple[Answer, Answer]:
    status = conv.ask(PCP_STATUS)
    owner = Answer()
    if status.value == "in_progress":
        owner = conv.ask(PCP_OWNER)
    elif status.value != "sent":  # not received, or nobody could say: get it to a named person
        owner = conv.ask(PCP_ROUTE)
    if not conv.ended:  # their reply here is evidence too ("Priya will fax it once Dr. Chen signs")
        conv.say("Thank you. Please fax the signed order to 312-555-0100, attention care coordination.")
    if not conv.ended:
        conv.close("I'll check back tomorrow. Thanks so much. Goodbye.")
    return status, owner


def pcp_correction(conv: Conversation, problems: list[str]) -> Answer:
    a = conv.ask(Question(
        "will_correct",
        f"Hi, this is {AGENT} about Eleanor Martinez's wheelchair order. Thank you for sending it. Medicare will reject it as "
        f"written: {problems[0]} It needs to read 'standard manual wheelchair, K0001', signed by Dr. Chen. "
        "Could you correct it and fax it back?", "bool"))
    if not conv.ended:
        conv.close("Thank you so much. Goodbye.")
    return a


def verify_identity(conv: Conversation, opener: str, case: dict) -> bool:
    a = conv.ask(Question("dob", opener + " Before I share anything, could you please tell me your date of birth?", "text",
                          hint="the date of birth exactly as they said it"))
    ok = a.status == "grounded" and rules.identity_matches(a.quote, case)  # her words, not the model's reading
    if ok:
        conv.unlocked |= set(TOPICS)
    elif not conv.ended:
        conv.close("I'm sorry, I can't go over details without confirming that. We'll call back another time. Goodbye.")
    return ok


QUESTION_TYPES = ("none", "confirm", "cost", "billing", "deductible", "delivery", "who_to_call", "other")
QUESTION_HINT = ('if she asks something, intent is "answer" and value is the kind of question she asked: "confirm" if she repeats '
                 'the numbers back to check she has them right; "billing" if she asks how or when she gets billed or pays; '
                 '"cost" if she asks how much; "none" if she has no questions or says thanks. If she reads numbers back AND '
                 'asks something new, report the new question, not "confirm"')
QUESTION_KIND = Question("question_type", "Do you have any questions?", "enum", QUESTION_TYPES, hint=QUESTION_HINT)
DATE_WORDS = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|"
                        r"july|august|september|october|november|december|tomorrow|next week)\b", re.I)
CALLBACK_LINE = "I want to get this right for you, so someone from your care team will call you back to go through it with you."


def patient_update(conv: Conversation, case: dict, supplier: str, delivery: str, cost: rules.Cost) -> dict:
    """Returns {"identity": bool, "understood": bool|None, "questions": [..]}."""
    out = {"identity": False, "understood": None, "questions": [], "callback": []}
    if not verify_identity(conv, f"Hi, this is {AGENT}, a care coordinator on Eleanor Martinez's care team. Am I speaking with Eleanor?", case):
        return out
    out["identity"] = True
    faq = {
        "cost": (f"Medicare rents the chair for you. Because you don't have a supplemental plan, you'll pay about "
                 f"${cost.start_amount:.0f} a month for the first {cost.start_months} months, while your yearly deductible is used up, "
                 f"then about ${cost.then_amount:.0f} a month, for up to {cost.months} months in all, about ${cost.total:.0f} in total. "
                 "After that the chair is yours. These are estimates; the supplier will send the exact bill."),
        "deductible": (f"The deductible is the first ${rules.PART_B_DEDUCTIBLE:.0f} or so of covered medical costs each year that you pay "
                       f"yourself before Medicare starts paying its share. The wheelchair rental uses it up, which is why it's about "
                       f"${cost.start_amount:.0f} a month at first, then it drops to about ${cost.then_amount:.0f}."),
        "delivery": f"{supplier} will bring it to your apartment on {delivery}. They'll call you before they come.",
        "who_to_call": f"You can call me, {AGENT}, at your care team's number, or {supplier} about the delivery itself.",
        "billing": ("The supplier usually bills you once a month for your share while you're renting it. "
                    "They'll confirm exactly how when they deliver."),
        "other": "That's a good question. I'll have someone from your care team call you back about it.",
    }
    short = {
        "cost": f"about ${cost.start_amount:.0f} a month at first, then about ${cost.then_amount:.0f} a month, about ${cost.total:.0f} in all.",
        "deductible": f"you pay the first part of the year's costs yourself, which is why it's about ${cost.start_amount:.0f} at first.",
        "billing": "it's usually a monthly bill from the supplier for your share.",
    }
    delivery_day = set(rules.spoken_numbers(delivery))

    def promise_callback(kind: str) -> None:
        if kind not in out["callback"]:
            out["callback"].append(kind)

    reply = conv.say(
        f"Thank you, Eleanor. Good news: Dr. Chen signed the order for your wheelchair, and {supplier} will deliver it on "
        f"{delivery}. {faq['cost']} Do you have any questions?")
    for turn in range(5):
        if conv.ended:
            return out
        it = conv.interpret(QUESTION_KIND, reply)
        kind = (it.value or "").lower()
        if it.intent not in ("answer", "question") or kind not in QUESTION_TYPES:
            kind = "other" if it.intent == "question" else "none"
        if kind == "none":
            break
        out["questions"].append(kind)
        if kind == "confirm":
            # Code, not the model, checks what she read back: both amounts, or the delivery day.
            said = set(rules.spoken_numbers(reply))
            amounts = {round(cost.start_amount), round(cost.then_amount), round(cost.total)}
            if not said & amounts and DATE_WORDS.search(reply):  # she is checking the delivery date, not the cost
                right = delivery_day <= said
                reply = conv.say(f"{'Yes,' if right else 'Not quite, it comes'} {delivery}. Anything else?")
                continue
            if round(cost.start_amount) in said and round(cost.then_amount) in said:
                again = out["understood"]
                out["understood"] = True  # she taught it back unprompted
                reply = conv.say("You've got it. Is there anything else on your mind?" if again
                                 else "Yes, that's exactly right. Anything else?")
            else:
                reply = conv.say(f"Not quite, let me say it simply: {short['cost']} Anything else?")
            continue
        if kind == "other":
            promise_callback(kind)
        key = f"faq:{kind}"
        # A second ask gets the short form if there is one; with no short form, a person calls her back instead.
        line = conv.repeat_ok(key, faq[kind], short.get(kind)) if kind in short or key not in conv.told else None
        if line is None:  # asked a third time: a person should go through it with her, not another recital
            promise_callback(kind)
            conv.say(CALLBACK_LINE)
            break
        if turn == 4:  # out of turns but she's still asking: answer, and never hang up on a question
            conv.say(f"{line} If anything else comes up, someone from your care team will call you back.")
            break
        reply = conv.say(f"{line} Anything else?")
    if not out["understood"] and not conv.ended:
        # teach-back: the standard way to check a patient understood, not just heard
        tb = conv.ask(Question("monthly_cost", "Just so I know I explained it well, about how much will you pay each month to start with?",
                               "int", hint="dollars, as a whole number", tentative_ok=True))
        out["understood"] = tb.status == "grounded" and abs(int(tb.value) - cost.start_amount) <= 2
        if not out["understood"] and not conv.ended:
            conv.close(f"No problem, it's confusing. It's {short['cost']} We'll also mail you a letter with this. "
                       "Thank you, Eleanor. Take care. Goodbye.")
    if not conv.ended:
        conv.close("Thank you, Eleanor. We'll check in after the delivery. Take care. Goodbye.")
    return out


def delivery_check(conv: Conversation, case: dict) -> tuple[bool, Optional[bool]]:
    """Returns (identity verified, arrived: True/False/None if unclear)."""
    if not verify_identity(conv, f"Hi, this is {AGENT} from your care team, checking on your wheelchair delivery. Am I speaking with Eleanor?", case):
        return False, None
    a = conv.ask(Question("arrived", "Did your wheelchair arrive, and is it working for you?", "bool",
                          hint="yes only if it arrived"))
    if not conv.ended:
        conv.close("Wonderful. Thank you, Eleanor. Goodbye." if a.value else "Thank you, I'll look into it right away. Goodbye.")
    return True, (a.value if a.status == "grounded" else None)


# ---------------- reading the faxed order ----------------
class Field(BaseModel):
    value: Optional[str] = None
    quote: Optional[str] = None


class OrderExtraction(BaseModel):
    beneficiary_name: Field
    order_date: Field
    item_description: Field
    hcpcs_code: Field
    quantity: Field
    practitioner_name: Field
    practitioner_npi: Field
    signed: Field


EXTRACT_SYSTEM = """You extract fields from a faxed Medicare written order for durable medical equipment. Copy, never infer.
For every field give value and quote. quote is the exact text from the document that shows the value, copied verbatim.
If a field is absent or unreadable, value and quote are null.
Formats: order_date as YYYY-MM-DD; quantity as digits; hcpcs_code as the code only (e.g. K0001); signed is "yes" only if a practitioner signature line is present and filled, else "no"."""


def _order_value_in_quote(name: str, value: str, quote: str) -> bool:
    nq = f" {_flatten(quote)} "
    if name == "signed":
        return True
    if name == "order_date":
        d = rules.parse_date(value)
        return d is not None and any(f" {x} " in nq for x in (f"{d:%m %d %Y}", f"{d:%Y %m %d}", f"{d.month} {d.day} {d.year}"))
    return f" {_flatten(str(value))} " in nq


def read_order(llm: ModelClient, document: str) -> tuple[dict, list[str]]:
    """Returns (fields that passed the quote check, names of fields dropped for failing it)."""
    ex = llm.json("extract", EXTRACT_SYSTEM, f"Document:\n<<<\n{document}\n>>>", OrderExtraction)
    fields, dropped = {}, []
    for name in OrderExtraction.model_fields:
        f: Field = getattr(ex, name)
        if f.value is None:
            continue
        if not grounded(f.quote, document) or not _order_value_in_quote(name, f.value, f.quote):
            dropped.append(name)
            continue
        fields[name] = f.value
    if "signed" in fields:
        fields["signed"] = str(fields["signed"]).lower() == "yes"
    if "quantity" in fields:
        m = re.search(r"\d+", str(fields["quantity"]))
        fields["quantity"] = int(m.group()) if m else None
    return fields, dropped
