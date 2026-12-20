"""Runs one case on a simulated clock until it is RESOLVED or ESCALATED.

A to-do list of timed tasks drives everything. Each task makes at most a few calls,
records events, asks rules.py what to do next, and schedules follow-ups. The clock
jumps to the next task, so four days of case work run in a few minutes.

Two tracks run side by side and meet once:
  suppliers: rank by distance -> call in waves -> commit -> verify next day -> 48h silence tripwire
  order:     call the practice -> follow up daily -> get it routed to a named person -> read and check the fax
  match:     valid order + confirmed supplier -> schedule delivery -> tell Eleanor -> confirm delivery
"""
from __future__ import annotations

import heapq
import itertools
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from . import calls, rules
from .providers import ModelClient, ModelError
from .sim import World


@dataclass
class SupplierLead:
    id: str
    name: str
    phone: str
    km: float
    status: str = "untried"     # untried, retry, committed, confirmed, rejected, unreachable, dropped
    no_answers: int = 0
    schedule_attempts: int = 0
    callbacks: int = 0
    facts: dict = field(default_factory=dict)
    quotes: dict = field(default_factory=dict)
    reason: str = ""
    committed_at: datetime | None = None
    retry_at: datetime | None = None


@dataclass
class OrderState:
    status: str = "not_requested"  # requested, routed, valid, invalid
    owner: str | None = None
    first_call: datetime | None = None
    corrections: int = 0
    problems: list[str] = field(default_factory=list)
    fields: dict = field(default_factory=dict)


class Coordinator:
    def __init__(self, data_dir: Path, world: World, llm: ModelClient, out_dir: Path, fast: bool = False):
        self.case = json.loads((data_dir / "case.json").read_text())
        directory = json.loads((data_dir / "suppliers.json").read_text())["suppliers"]
        centroids = json.loads((data_dir / "zip_centroids.json").read_text())
        ranked = rules.by_distance(directory, self.case["patient"]["zip"], centroids)
        if fast:
            ranked = ranked[:5]
        self.suppliers = [SupplierLead(s["id"], s["name"], s["phone"], round(d, 1)) for s, d in ranked]
        self.world, self.llm, self.out = world, llm, out_dir
        self.now = datetime.fromisoformat(self.case["opened_at"])
        self.opened = self.now
        self.order = OrderState()
        self.status = "WORKING"
        self.escalation: rules.Handoff | None = None
        self.delivery: datetime | None = None
        self.patient_attempts = 0
        self.delivery_attempts = 0
        self.patient_result: dict | None = None
        self.events: list[dict] = []
        self.calls: list[dict] = []
        self._q: list = []
        self._seq = itertools.count()
        self.llm_failures = 0
        (out_dir / "transcripts").mkdir(parents=True, exist_ok=True)

    # ---------------- plumbing ----------------
    def log(self, kind: str, msg: str, **data) -> None:
        e = {"t": self.now.isoformat(timespec="minutes"), "kind": kind, "msg": msg, **data}
        self.events.append(e)
        print(f"  {self.now:%a %d %b %H:%M}  {kind:<22} {msg}")

    def at(self, when: datetime, task: str, *args) -> None:
        heapq.heappush(self._q, (rules.business_time(when), next(self._seq), task, args))

    def _conversation(self, persona, audience: str):
        return calls.Conversation(self.llm, persona, audience, reintro=calls.INTRO if audience == "supplier" else "")

    def _save_call(self, conv, label: str, outcome: str) -> None:
        n = len(self.calls) + 1
        path = self.out / "transcripts" / f"{n:02d}_{label}.txt"
        path.write_text(f"{label}  |  {self.now:%a %d %b %Y %H:%M}  |  outcome: {outcome}\n\n{conv.transcript}\n")
        self.calls.append({"n": n, "t": self.now.isoformat(timespec="minutes"), "label": label, "outcome": outcome,
                           "lines": len(conv.turns), "ungrounded_discarded": conv.ungrounded, "file": path.name})
        for d in conv.discarded:
            self.log("answer.discarded", f"{label}: model claimed {d['question']}={d['claimed_value']!r} "
                     f"quoting {d['claimed_quote']!r}, but those words weren't said. Treated as unknown.", **d)
        for key in conv.gave_up:
            self.log("question.dropped", f"{label}: they kept asking us instead of answering {key}; left unknown rather than repeat ourselves.")

    def run(self) -> None:
        self.log("case.opened", f"{self.case['patient']['name']}, {self.case['equipment']['description']} ({self.case['equipment']['hcpcs']}), ZIP {self.case['patient']['zip']}")
        self.at(self.now, "source")
        self.at(self.now, "pcp_followup")
        self.at(self.opened + timedelta(days=rules.ORDER_DEADLINE_DAYS), "order_deadline")
        while self._q and self.status == "WORKING":
            fax = self.world.next_fax()  # an inbound fax is an event like any other task
            if fax and fax[0] <= self._q[0][0]:
                when, task, args = fax[0], "inbound_fax", (fax[1],)
            else:
                when, _, task, args = heapq.heappop(self._q)
            self.now = max(self.now, when)
            try:
                getattr(self, task)(*args)
                self.llm_failures = 0
            except ModelError as e:
                self.llm_failures += 1
                self.log("llm.failed", f"{task}: {str(e).splitlines()[0][:150]}", detail=str(e))
                if self.llm_failures >= 3:
                    self.escalate("llm_down")
                elif task == "inbound_fax":
                    self.world.defer_fax(args[0], self.now + timedelta(hours=1))  # fax stays unread, retried later
                else:
                    self.at(self.now + timedelta(hours=1), task, *args)  # same step, retried later
            self.llm.save()
        if self.status == "WORKING":
            self.escalate("no_supplier" if not self._live_supplier() else "order_stalled", "ran out of scheduled work")
        self.log("case.closed", self.status)

    def escalate(self, trigger: str, detail: str = "") -> None:
        if self.status != "WORKING":
            return
        self.escalation = rules.escalation_for(trigger, self.case, detail)
        self.status = "ESCALATED"
        self.log("case.escalated", f"{trigger}: {self.escalation.ask}")

    def _live_supplier(self) -> SupplierLead | None:
        return next((s for s in self.suppliers if s.status in ("committed", "confirmed")), None)

    # ---------------- supplier track ----------------
    def source(self) -> None:
        if self._live_supplier():
            return
        due = [s for s in self.suppliers if s.status == "untried" or (s.status == "retry" and s.retry_at <= self.now)]
        wave = due[: rules.WAVE_SIZE]
        if not wave:
            waiting = [s for s in self.suppliers if s.status == "retry"]
            if waiting:
                self.at(min(s.retry_at for s in waiting), "source")
            else:
                self.escalate("no_supplier", f"{len(self.suppliers)} suppliers tried")
            return
        for s in wave:
            if self._live_supplier():
                break
            self.call_supplier(s)
        if not self._live_supplier():
            self.at(self.now + timedelta(hours=1), "source")

    def call_supplier(self, s: SupplierLead) -> None:
        if not self.world.dial(s.id):
            s.no_answers += 1
            if s.no_answers >= rules.MAX_DIAL_ATTEMPTS:
                s.status, s.reason = "unreachable", f"No answer after {s.no_answers} attempts."
                self.log("supplier.unreachable", f"{s.name}: {s.reason}")
            else:
                s.status, s.retry_at = "retry", rules.after(self.now, rules.NO_ANSWER_RETRY_H)
                self.log("supplier.no_answer", f"{s.name} ({s.km} km): no answer, retry {s.retry_at:%a %H:%M}")
            return
        conv = self._conversation(self.world.supplier_callee(s.id, "intake", self.now), "supplier")
        facts, quotes = calls.supplier_intake(conv)
        s.facts.update(facts)
        s.quotes.update(quotes)
        a = rules.judge_supplier(s.facts)
        self._save_call(conv, f"supplier_{s.id}_intake", a.verdict)
        if a.verdict == "reject":
            s.status, s.reason = "rejected", a.reason
            self.log("supplier.rejected", f"{s.name}: {a.reason}", evidence=quotes)
        elif a.verdict == "commit":
            s.status, s.committed_at, s.reason = "committed", self.now, a.reason
            self.world.committed.add(s.id)
            (self.out / f"referral_{s.id}.txt").write_text(rules.referral(self.case, s.name, f"{self.now:%m/%d/%Y}"))
            self.log("supplier.committed", f"{s.name}: {a.reason} Referral faxed. Verify {rules.after(self.now, rules.VERIFY_COMMIT_AFTER_H):%a %H:%M}, silence tripwire at +{rules.SILENCE_TRIPWIRE_H}h.", evidence=quotes)
            self.at(self.now + timedelta(hours=rules.VERIFY_COMMIT_AFTER_H), "verify_supplier", s.id)
            self.at(self.now + timedelta(hours=rules.SILENCE_TRIPWIRE_H), "silence_tripwire", s.id)
        else:
            if s.callbacks >= rules.MAX_HEDGE_CALLBACKS:
                s.status, s.reason = "rejected", f"Still could not confirm after a callback: {', '.join(a.missing)}."
                self.log("supplier.rejected", f"{s.name}: {s.reason}")
            else:
                s.callbacks += 1
                s.status, s.retry_at = "retry", rules.after(self.now, rules.CALLBACK_AFTER_H)
                self.log("supplier.unconfirmed", f"{s.name}: {a.reason}; callback {s.retry_at:%a %H:%M}")

    def verify_supplier(self, sid: str) -> None:
        s = self._sup(sid)
        if s.status != "committed":
            return
        if not self.world.dial(s.id):
            self.log("supplier.verify_no_answer", f"{s.name}: no answer to the follow-up; retry {rules.after(self.now, rules.NO_ANSWER_RETRY_H):%a %H:%M}")
            self.at(self.now + timedelta(hours=rules.NO_ANSWER_RETRY_H), "verify_supplier", sid)
            return
        conv = self._conversation(self.world.supplier_callee(s.id, "verify", self.now), "supplier")
        a = calls.supplier_verify(conv)
        ok = a.status == "grounded" and a.value is True
        self._save_call(conv, f"supplier_{s.id}_verify", "confirmed" if ok else "not confirmed")
        if ok:
            s.status = "confirmed"
            self.log("supplier.confirmed", f"{s.name} confirmed: \"{a.quote}\"")
            self.try_match()
        else:
            self.log("supplier.unconfirmed", f"{s.name} did not confirm; tripwire still armed")
            self.at(self.now + timedelta(hours=rules.NO_ANSWER_RETRY_H), "verify_supplier", sid)

    def silence_tripwire(self, sid: str) -> None:
        s = self._sup(sid)
        if s.status != "committed":
            return
        s.status, s.reason = "dropped", f"Said yes, then no confirmation within {rules.SILENCE_TRIPWIRE_H}h."
        self.log("supplier.dropped", f"{s.name}: {s.reason} Sourcing resumes, no human needed.")
        self.at(self.now, "source")

    def _sup(self, sid: str) -> SupplierLead:
        return next(s for s in self.suppliers if s.id == sid)

    # ---------------- order track ----------------
    def pcp_followup(self) -> None:
        if self.order.status in ("valid",) or self.status != "WORKING":
            return
        conv = self._conversation(self.world.practice_callee("status"), "pcp")
        status, owner = calls.pcp_status(conv)
        self.order.first_call = self.order.first_call or self.now
        outcome = status.value if status.status == "grounded" else "unclear"
        self._save_call(conv, "pcp_status", outcome)
        if owner.status == "grounded":
            self.order.owner = str(owner.value)
        if outcome == "not_received":
            self.log("order.lost", f"Practice has no record of the request. Routed to: {self.order.owner or 'nobody named'}")
        elif outcome == "in_progress":
            self.log("order.in_progress", f"In progress; owner: {self.order.owner or 'front desk only, no named owner'}")
        elif outcome == "sent":
            self.log("order.sent", "Practice says the signed order was faxed")
        else:
            self.log("order.unclear", "Could not get a clear status")
        if self.order.owner and self.order.status in ("not_requested", "requested"):
            self.order.status = "routed"
            self.log("order.routed", f"Request is with a named person: {self.order.owner}")
        elif self.order.status == "not_requested":
            self.order.status = "requested"
        self.world.after_pcp_call(self.now, self.order.owner)
        self.at(self.now + timedelta(hours=rules.PCP_FOLLOWUP_H), "pcp_followup")

    def inbound_fax(self, doc: str) -> None:
        fields, dropped = calls.read_order(self.llm, doc)  # may raise ModelError: the fax then stays pending
        self.world.ack_fax(doc)
        (self.out / f"fax_{self.world.faxes_delivered}.txt").write_text(doc)
        if dropped:
            self.log("order.fields_dropped", f"Values not backed by the fax text, discarded: {', '.join(dropped)}")
        check = rules.check_written_order(fields, self.case)
        self.order.fields = fields
        if check.valid:
            self.order.status = "valid"
            self.log("order.valid", f"Signed order received and checked: {fields.get('hcpcs_code')}, {fields.get('item_description')}, signed by {fields.get('practitioner_name')}")
            self.try_match()
        else:
            self.order.status, self.order.problems = "invalid", check.problems
            self.log("order.invalid", "; ".join(check.problems))
            if self.order.corrections >= rules.MAX_ORDER_CORRECTIONS:
                self.escalate("order_wrong_twice", check.problems[0])
            else:
                self.order.corrections += 1
                self.at(self.now, "request_correction")

    def request_correction(self) -> None:
        conv = self._conversation(self.world.practice_callee("correction"), "pcp")
        a = calls.pcp_correction(conv, self.order.problems)
        self._save_call(conv, "pcp_correction", "agreed" if a.value else "unclear")
        self.log("order.correction_requested", f"Asked {self.order.owner or 'the practice'} to fix: {self.order.problems[0]}")
        self.order.status = "routed"
        self.world.after_correction_call(self.now)

    def order_deadline(self) -> None:
        if self.order.status != "valid":
            self.escalate("order_stalled", f"status '{self.order.status}', owner {self.order.owner or 'none'}")

    # ---------------- match, patient, delivery ----------------
    def try_match(self) -> None:
        s = self._live_supplier()
        if self.order.status == "valid" and s and s.status == "confirmed" and not self.delivery:
            self.at(self.now, "schedule_delivery", s.id)

    def schedule_delivery(self, sid: str) -> None:
        s = self._sup(sid)
        if s.schedule_attempts >= rules.MAX_DIAL_ATTEMPTS:
            s.status, s.reason = "dropped", "Confirmed, then could not be reached to set a delivery date."
            self.log("supplier.dropped", f"{s.name}: {s.reason} Sourcing resumes.")
            self.at(self.now, "source")
            return
        s.schedule_attempts += 1
        if not self.world.dial(s.id):
            self.at(self.now + timedelta(hours=rules.NO_ANSWER_RETRY_H), "schedule_delivery", sid)
            return
        conv = self._conversation(self.world.supplier_callee(s.id, "schedule", self.now), "supplier")
        a = calls.supplier_schedule(conv, f"{self.now:%A %B %-d}")
        if a.status != "grounded":
            self._save_call(conv, f"supplier_{sid}_schedule", "no date")
            self.log("delivery.unclear", f"{s.name} gave no clear date; retry")
            self.at(self.now + timedelta(hours=rules.NO_ANSWER_RETRY_H), "schedule_delivery", sid)
            return
        self.delivery = (self.now + timedelta(days=int(a.value))).replace(hour=10, minute=0)
        self._save_call(conv, f"supplier_{sid}_schedule", f"delivery {self.delivery:%a %d %b}")
        self.log("delivery.scheduled", f"{s.name} delivers {self.delivery:%A %d %b}, morning. Order faxed with code {self.order.fields.get('hcpcs_code')}.")
        self.at(self.now + timedelta(hours=1), "patient_update")

    def patient_update(self) -> None:
        if not self.world.dial("patient"):
            self.patient_attempts += 1
            if self.patient_attempts >= rules.PATIENT_MAX_ATTEMPTS:
                self.escalate("patient_unreachable")
            else:
                self.log("patient.no_answer", f"Eleanor did not answer (attempt {self.patient_attempts}); retry")
                self.at(self.now + timedelta(hours=rules.PATIENT_RETRY_H), "patient_update")
            return
        s = self._live_supplier()
        cost = rules.patient_cost()
        conv = self._conversation(self.world.eleanor_callee("update"), "patient")
        r = calls.patient_update(conv, self.case, s.name, f"{self.delivery:%A, %B %-d}", cost)
        self.patient_result = r
        self._save_call(conv, "patient_update", "informed" if r["identity"] else "identity not verified")
        if not r["identity"]:
            self.escalate("identity_failed")
            return
        self.log("patient.informed", f"Eleanor told delivery date and cost (~${cost.start_amount:.0f}/mo for {cost.start_months} months, then ~${cost.then_amount:.0f}/mo). "
                 f"Questions: {', '.join(r['questions']) or 'none'}. Teach-back {'passed' if r['understood'] else 'failed; re-explained, letter to follow'}."
                 + (f" Promised a call back from a person about: {', '.join(r['callback'])}." if r["callback"] else ""))
        self.at(self.delivery + timedelta(hours=6), "delivery_check")

    def delivery_check(self) -> None:
        self.delivery_attempts += 1
        if self.delivery_attempts > rules.PATIENT_MAX_ATTEMPTS:
            self.escalate("patient_unreachable", "after delivery day")
            return
        if not self.world.dial("patient"):
            self.at(self.now + timedelta(hours=rules.PATIENT_RETRY_H), "delivery_check")
            return
        conv = self._conversation(self.world.eleanor_callee("delivered"), "patient")
        identity, arrived = calls.delivery_check(conv, self.case)
        self._save_call(conv, "patient_delivery_check", "identity not verified" if not identity else f"arrived={arrived}")
        if not identity:
            self.escalate("identity_failed")
        elif arrived is True:
            self.status = "RESOLVED"
            self.log("case.resolved", "Eleanor confirms the wheelchair arrived. Claim can go out with K0001 matching the order.")
        elif arrived is False:
            self.escalate("delivery_failed", self._live_supplier().name if self._live_supplier() else "")
        else:
            self.log("delivery.unclear", "Eleanor's answer about the delivery was unclear; calling back")
            self.at(self.now + timedelta(hours=rules.PATIENT_RETRY_H), "delivery_check")
