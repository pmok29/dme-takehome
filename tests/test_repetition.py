"""Real runs showed callers asking the same thing over and over and the agent reciting the
same line each time. The agent may say a thing twice; the third time it moves on."""
import re

from dme import calls, rules
from dme.calls import Conversation, Interpretation, Question

CASE = {"patient": {"name": "Eleanor Martinez", "dob": "1954-04-12"}}


class Scripted:
    """Callee replies from a list; the interpreter classifies with simple rules."""

    def __init__(self, replies, classify):
        self.replies, self.classify = list(replies), classify
        self.greeting = "Hello?"

    def reply(self, llm, turns):
        return self.replies.pop(0) if self.replies else "Okay."

    def text(self, *a, **k):
        raise AssertionError("not used")

    def json(self, role, system, prompt, schema, **k):
        reply = re.search(r'last CALLEE line: "(.*)"$', prompt, re.S).group(1)
        return schema(**self.classify(prompt, reply))


def _agent_lines(conv):
    return [t.text for t in conv.turns if t.speaker == "agent"]


def test_supplier_demanding_medicare_id_gets_two_answers_then_we_move_on():
    def classify(prompt, reply):
        if "Medicare ID" in reply:
            return {"intent": "question", "asked_about": "member_id"}
        return {"intent": "answer", "value": "yes", "quote": reply}

    s = Scripted(["I need her Medicare ID first."] * 6 + ["Yes, we deliver there."], classify)
    conv = Conversation(s, s, "supplier")
    a = conv.ask(Question("has_k0001", "Do you have a K0001?", "bool"))
    lines = _agent_lines(conv)
    assert a.status == "unknown" and conv.gave_up == ["has_k0001"]
    assert sum("with the referral once you're taking the order" in l for l in lines) == 2       # said, then said once more firmly
    assert lines[2].startswith("As I mentioned")
    assert "Medicare number" in lines[1] and "1954" not in " ".join(lines) and "MK73" not in " ".join(lines)
    b = conv.ask(Question("serves_area", "Do you deliver to 60625?", "bool"))
    assert _agent_lines(conv)[-1].startswith("Understood, we'll leave that one")
    assert len(set(_agent_lines(conv))) == len(_agent_lines(conv))     # no line repeated word for word


def _patient(replies, kinds):
    kinds = list(kinds)

    def classify(prompt, reply):
        pending = re.search(r'Pending question the coordinator asked: "(.*?)"\n', prompt, re.S).group(1)
        if "date of birth" in pending:
            return {"intent": "answer", "value": reply, "quote": reply}
        if pending == "Do you have any questions?":
            return {"intent": "answer", "value": kinds.pop(0) if kinds else "none", "quote": reply}
        m = re.search(r"\d+", reply)
        return {"intent": "answer", "value": m.group(), "quote": reply} if m else {"intent": "hedge"}

    s = Scripted(["April twelfth, nineteen fifty-four."] + replies, classify)
    return Conversation(s, s, "patient")


def test_patient_asking_billing_three_times_gets_a_person_not_a_recital():
    cost = rules.patient_cost()
    conv = _patient(["Will I get a bill each month?", "So is it monthly?", "When does the money come out?", "About 30."],
                    ["billing", "billing", "billing"])
    r = calls.patient_update(conv, CASE, "ChicagoLand", "Friday, January 22", cost)
    lines = _agent_lines(conv)
    assert r["callback"] == ["billing"] and r["questions"] == ["billing"] * 3
    assert sum("bills you once a month" in l for l in lines) == 1
    assert any(l.startswith("As I mentioned") for l in lines)
    assert any("call you back" in l for l in lines)
    assert len(set(lines)) == len(lines)


def test_patient_reading_numbers_back_is_checked_by_code():
    cost = rules.patient_cost()
    right = f"So {int(cost.start_amount)} dollars a month, then {int(cost.then_amount)} after that. Is that correct?"
    conv = _patient([right, "No, thank you."], ["confirm", "none"])
    r = calls.patient_update(conv, CASE, "ChicagoLand", "Friday, January 22", cost)
    assert r["understood"] is True and "Yes, that's exactly right." in _agent_lines(conv)[2]

    conv = _patient(["So fifty dollars a month, is that right?", "No, thank you.", "About 30."], ["confirm", "none"])
    r = calls.patient_update(conv, CASE, "ChicagoLand", "Friday, January 22", cost)
    assert _agent_lines(conv)[2].startswith("Not quite") and r["understood"] is True  # passed the teach-back after


def test_patient_still_asking_at_the_end_is_not_hung_up_on():
    cost = rules.patient_cost()
    asks = ["What's the deductible?", "When does it come?", "Who do I call?", "Is it billed monthly?",
            "Is there a delivery fee?", "About 30."]
    conv = _patient(asks, ["deductible", "delivery", "who_to_call", "billing", "other"])
    r = calls.patient_update(conv, CASE, "ChicagoLand", "Friday, January 22", cost)
    reply_to_last = _agent_lines(conv)[6]
    assert "call you back" in reply_to_last and r["callback"] == ["other"]
