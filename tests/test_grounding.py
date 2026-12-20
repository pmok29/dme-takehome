"""The model may claim an answer; code decides whether it was actually said."""
from pathlib import Path

from dme import calls
from dme.calls import Conversation, Interpretation, Question


def test_grounded_matches_verbatim_and_light_formatting():
    said = "Yeah, we've got a K0001 on the floor right now!"
    assert calls.grounded("we've got a K0001 on the floor", said)
    assert calls.grounded("We've got a k0001  on the floor right now", said)
    assert not calls.grounded("we have plenty in stock", said)
    assert not calls.grounded("", said)


def test_grounding_is_whole_words():
    assert not calls.grounded("no", "I don't know, I'd have to check.")
    assert not calls.grounded("yes", "Bless your eyes.")
    assert calls.grounded("no", "No, we're not taking new patients.")


def test_value_must_be_backed_by_its_quote():
    days = calls.Question("lead_days", "How many days?", "int")
    assert calls.value_supported(days, 5, "about 5 days")
    assert not calls.value_supported(days, 5, "we're closed on weekends")
    owner = calls.Question("owner", "Who?", "text")
    assert not calls.value_supported(owner, "Priya", "I'll pass it on to the doctor")


class LyingLLM:
    """Interpreter that claims a yes with a quote nobody said."""

    def __init__(self, reply):
        self.reply = reply

    def text(self, *a, **k):
        return self.reply

    def json(self, role, system, prompt, schema, **k):
        return schema(intent="answer", value="yes", quote="yes we have it in stock")


class Callee:
    greeting = "Hello?"

    def __init__(self, reply):
        self.r = reply

    def reply(self, llm, turns):
        return self.r


def test_fabricated_answer_is_discarded():
    reply = "Let me check with the warehouse and get back to you."
    conv = Conversation(LyingLLM(reply), Callee(reply), "supplier")
    a = conv.ask(Question("has_k0001", "Do you have a K0001?", "bool"))
    assert a.status == "unknown" and a.value is None
    assert conv.ungrounded >= 1
    assert conv.discarded[0] == {"question": "has_k0001", "claimed_value": "yes", "claimed_quote": "yes we have it in stock"}


def test_order_field_with_unfound_quote_is_dropped():
    class Extractor:
        def json(self, role, system, prompt, schema, **k):
            f = lambda v, q: {"value": v, "quote": q}
            return schema.model_validate({
                "beneficiary_name": f("Eleanor Martinez", "Beneficiary: Eleanor Martinez"),
                "order_date": f("2027-01-13", "Order date: 01/13/2027"),
                "item_description": f("Standard manual wheelchair", "Item: Standard manual wheelchair"),
                "hcpcs_code": f("K0001", "HCPCS: K0001"),     # the fax actually says K0004
                "quantity": f("1", "Quantity: 1"),
                "practitioner_name": f("Sarah Chen, MD", "Sarah Chen, MD"),
                "practitioner_npi": f(None, None),
                "signed": f("yes", "/s/ Sarah Chen, MD"),
            })

    doc = ("Beneficiary: Eleanor Martinez\nOrder date: 01/13/2027\nItem: Standard manual wheelchair   HCPCS: K0004   "
           "Quantity: 1\nOrdering practitioner: Sarah Chen, MD\nPractitioner signature: /s/ Sarah Chen, MD")
    fields, dropped = calls.read_order(Extractor(), doc)
    assert "hcpcs_code" in dropped and "hcpcs_code" not in fields
    assert fields["signed"] is True and fields["quantity"] == 1


def test_real_quote_with_wrong_value_is_dropped():
    class Extractor:
        def json(self, role, system, prompt, schema, **k):
            f = lambda v, q: {"value": v, "quote": q}
            none = f(None, None)
            return schema.model_validate({"beneficiary_name": none, "order_date": f("2027-01-13", "Order date: 01/14/2027"),
                                          "item_description": none, "hcpcs_code": f("K0001", "HCPCS: K0004"),
                                          "quantity": none, "practitioner_name": none, "practitioner_npi": none, "signed": none})

    doc = "Order date: 01/14/2027\nHCPCS: K0004"
    fields, dropped = calls.read_order(Extractor(), doc)
    assert set(dropped) == {"hcpcs_code", "order_date"} and not fields


def test_disclosure_is_minimum_necessary():
    conv = Conversation(LyingLLM("x"), Callee("x"), "supplier")
    assert "1954" not in conv._disclose("dob")          # suppliers don't get her DOB on an intake call
    assert "60625" in conv._disclose("zip")
    patient = Conversation(LyingLLM("x"), Callee("x"), "patient")
    assert "Medicare" not in patient._disclose("insurance")  # nothing before identity is verified


def test_medicare_number_is_never_spoken():
    conv = Conversation(LyingLLM("x"), Callee("x"), "supplier")
    conv.unlocked |= set(calls.TOPICS)  # even with everything unlocked there is no line that carries it
    assert all("MK73" not in conv._disclose(t) for t in list(calls.TOPICS) + ["member_id"])


def test_boundaries():
    src = Path(calls.__file__).parent
    rules_src = (src / "rules.py").read_text()
    import re
    assert not re.search(r"^\s*(from \.providers|from dme\.providers|import dme\.providers)", rules_src, re.M)
    for f in ("calls.py", "rules.py", "casework.py", "casebrief.py"):
        assert "world.json" not in (src / f).read_text(), f
