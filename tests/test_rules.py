import json
from datetime import datetime
from pathlib import Path

from dme import rules

DATA = Path(__file__).resolve().parent.parent / "data"
CASE = json.loads((DATA / "case.json").read_text())

GOOD = dict(accepting_medicare=True, has_k0001=True, serves_area=True, lead_days=5, will_take_order=True)


def test_supplier_commit_needs_every_fact():
    assert rules.judge_supplier(GOOD).verdict == "commit"
    partial = {k: v for k, v in GOOD.items() if k != "has_k0001"}
    a = rules.judge_supplier(partial)
    assert a.verdict == "callback" and a.missing == ["has_k0001"]


def test_any_disqualifier_rejects_even_with_unknowns():
    assert rules.judge_supplier({"accepting_medicare": False}).verdict == "reject"
    assert rules.judge_supplier({**GOOD, "lead_days": 21}).verdict == "reject"
    assert rules.judge_supplier({**GOOD, "serves_area": False}).verdict == "reject"


def test_ranking_uses_eleanors_real_zip():
    directory = json.loads((DATA / "suppliers.json").read_text())["suppliers"]
    cents = json.loads((DATA / "zip_centroids.json").read_text())
    ranked = [s["name"] for s, _ in rules.by_distance(directory, "60625", cents)]
    assert ranked[:3] == ["Prairie State Medical Supply", "Belmont Medical Equipment", "Northside CarePlus Equipment"]
    assert ranked[-1] in ("South Loop Medical Supply", "ChicagoLand Durable Medical", "Roosevelt Medical Supply Co")


ORDER = dict(beneficiary_name="Eleanor Martinez", order_date="2027-01-13", item_description="Standard manual wheelchair",
             hcpcs_code="K0001", quantity=1, practitioner_name="Sarah Chen, MD", practitioner_npi="1234567890", signed=True)


def test_valid_order_passes():
    assert rules.check_written_order(ORDER, CASE).valid


def test_wrong_code_and_description_both_fail():
    r = rules.check_written_order({**ORDER, "hcpcs_code": "K0004"}, CASE)
    assert not r.valid and "K0004" in r.problems[0]
    r = rules.check_written_order({**ORDER, "item_description": "Standard lightweight wheelchair"}, CASE)
    assert not r.valid and any("lightweight" in p for p in r.problems)


def test_unsigned_or_missing_fields_fail():
    assert not rules.check_written_order({**ORDER, "signed": False}, CASE).valid
    missing = {k: v for k, v in ORDER.items() if k != "order_date"}
    assert not rules.check_written_order(missing, CASE).valid
    assert not rules.check_written_order({**ORDER, "order_date": "2027-01-02"}, CASE).valid


def test_business_hours():
    fri_evening = datetime(2027, 1, 15, 18, 0)
    assert rules.business_time(fri_evening) == datetime(2027, 1, 18, 9, 0)
    assert rules.business_time(datetime(2027, 1, 12, 7, 30)) == datetime(2027, 1, 12, 9, 0)


def test_cost_works_through_the_deductible_month_by_month():
    c = rules.patient_cost(deductible_met=0)
    m = rules.K0001_MONTHLY_RENTAL_ALLOWED
    assert c.start_amount == m                                  # full rental while the deductible is used up
    assert c.start_months == int(rules.PART_B_DEDUCTIBLE // m)
    assert c.then_amount == round(0.2 * m, 2)
    assert c.total > c.start_amount * c.start_months           # nobody is told "$6 a month" for the whole time
    met = rules.patient_cost(deductible_met=rules.PART_B_DEDUCTIBLE)
    assert met.start_amount == met.then_amount == round(0.2 * m, 2)


def test_order_date_formats():
    for d in ("2027-01-13", "01/13/2027"):
        assert rules.check_written_order({**ORDER, "order_date": d}, CASE).valid, d
    r = rules.check_written_order({**ORDER, "order_date": "next tuesday"}, CASE)
    assert not r.valid and "unreadable" in r.problems[0]


def test_identity_check():
    for said in ["April 12th, 1954", "4/12/1954", "04-12-54", "1954-04-12", "Apr 12 1954",
                 "April twelfth, nineteen fifty-four",                                   # how people say it
                 "This is she, Eleanor Martinez. That's April twelfth, nineteen fifty-four.",  # "Mar"tinez is not March
                 "April twelfth, nineteen fifty four. Oh, speak up, dear, I'm 72",
                 "four twelve fifty-four"]:
        assert rules.identity_matches(said, CASE), said
    for said in ["April twenty-first, nineteen fifty-four", "April twelfth, nineteen sixty-four", "April twelfth",
                 "twelve four fifty-four", "Eleanor Martinez"]:
        assert not rules.identity_matches(said, CASE), said
    assert not rules.identity_matches("March 3 1950", CASE)
    assert not rules.identity_matches("April 21 1954", CASE)
    assert not rules.identity_matches("12/4/1954", CASE)
    assert not rules.identity_matches("1954", CASE)
    assert not rules.identity_matches(None, CASE)
