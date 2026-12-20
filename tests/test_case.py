"""End-to-end runs of the state machine, offline, one per scenario."""
from pathlib import Path

import pytest

from dme.casework import Coordinator
from dme.sim import World
from tests.scripted_providers import ScriptedProviders

DATA = Path(__file__).resolve().parent.parent / "data"


def run(scenario, tmp_path):
    case = Coordinator(DATA, World(DATA, scenario), ScriptedProviders(), tmp_path)
    case.run()
    kinds = [e["kind"] for e in case.events]
    return case, kinds


def test_default_resolves_without_a_human(tmp_path):
    case, kinds = run("default", tmp_path)
    assert case.status == "RESOLVED", kinds
    assert case.escalation is None
    by_id = {s.id: s for s in case.suppliers}
    assert by_id["sup-03"].status == "rejected"          # not taking Medicare
    assert by_id["sup-09"].status == "dropped"           # said yes, then went silent
    assert any(s.status == "confirmed" for s in case.suppliers)
    assert "order.lost" in kinds and "order.routed" in kinds and "order.valid" in kinds
    assert kinds.index("supplier.dropped") < kinds.index("delivery.scheduled")
    assert case.patient_result["identity"] and case.patient_result["understood"]
    # her Medicare number goes on the committed suppliers' referrals and nowhere else
    mbi = case.case["coverage"]["medicare_number"]
    referrals = sorted(p.name for p in tmp_path.glob("referral_*.txt"))
    assert referrals == ["referral_sup-07.txt", "referral_sup-09.txt"]
    assert all(mbi in (tmp_path / r).read_text() for r in referrals)
    assert not any(mbi in t.read_text() for t in (tmp_path / "transcripts").iterdir())
    assert mbi not in str(case.events)


def test_wrong_code_is_caught_and_corrected(tmp_path):
    case, kinds = run("wrong_code", tmp_path)
    assert "order.invalid" in kinds and "order.correction_requested" in kinds
    assert case.status == "RESOLVED"
    assert case.order.fields["hcpcs_code"] == "K0001"


def test_order_that_never_comes_escalates_with_one_ask(tmp_path):
    case, kinds = run("order_stalls", tmp_path)
    assert case.status == "ESCALATED"
    assert case.escalation.trigger == "order_stalled"
    assert "Sunrise" in case.escalation.contact


def test_no_supplier_escalates(tmp_path):
    case, kinds = run("all_decline", tmp_path)
    assert case.status == "ESCALATED"
    assert case.escalation.trigger == "no_supplier"
    assert "delivery.scheduled" not in kinds


@pytest.mark.parametrize("scenario", ["default", "wrong_code", "order_stalls", "all_decline"])
def test_calls_only_in_business_hours(tmp_path, scenario):
    case, _ = run(scenario, tmp_path)
    from datetime import datetime
    for c in case.calls:
        t = datetime.fromisoformat(c["t"])
        assert t.weekday() < 5 and 9 <= t.hour < 17, c


def test_fax_read_failure_keeps_the_fax_and_escalates_cleanly(tmp_path):
    from dme.providers import ModelError

    class FlakyExtract(ScriptedProviders):
        def json(self, role, *a, **k):
            if role == "extract":
                raise ModelError("provider down")
            return super().json(role, *a, **k)

    case = Coordinator(DATA, World(DATA, "default"), FlakyExtract(), tmp_path)
    case.run()  # must not raise
    assert case.status == "ESCALATED" and case.escalation.trigger == "llm_down"
    assert case.world.pending_fax, "the unread fax must not be lost"


def test_patient_says_it_never_came(tmp_path):
    class NoDelivery(ScriptedProviders):
        def _patient(self, s, q):
            return "No, nothing came today." if "arrive" in q else super()._patient(s, q)

    case = Coordinator(DATA, World(DATA, "default"), NoDelivery(), tmp_path)
    case.run()
    assert case.escalation.trigger == "delivery_failed"


def test_patient_who_never_answers_after_delivery_ends(tmp_path):
    world = World(DATA, "default")
    world.truth["patient"]["answers"] = [False, True, False]  # answers the update call, then never again
    case = Coordinator(DATA, world, ScriptedProviders(), tmp_path)
    case.run()
    assert case.status == "ESCALATED" and case.escalation.trigger == "patient_unreachable"
