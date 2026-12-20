"""What the care advocate reads in the morning. Built from the case record by code, no model."""
from __future__ import annotations

import json
from pathlib import Path

from . import rules


def write(case, out: Path) -> Path:
    (out / "events.jsonl").write_text("\n".join(json.dumps(e, default=str) for e in case.events) + "\n")
    (out / "calls.json").write_text(json.dumps(case.calls, indent=1))
    L: list[str] = []
    c = case.case
    L.append(f"# Case brief: {c['patient']['name']}, {c['equipment']['description']} ({c['equipment']['hcpcs']})\n")
    days = (case.now - case.opened).total_seconds() / 86400
    L.append(f"**Status: {case.status}** after {days:.1f} days of simulated time, {len(case.calls)} answered calls, "
             f"{sum(case.world.dials.values())} dials. Scenario: `{case.world.scenario}`.\n")

    L.append("## What needs you\n")
    if case.escalation:
        e = case.escalation
        L.append(f"**One thing:** {e.ask}\n\n**Call:** {e.contact}\n\n**Trigger:** `{e.trigger}`\n")
    else:
        L.append("Nothing. The case ran without a human.\n")
    if case.patient_result and case.patient_result.get("understood") is False:
        L.append("Soft flag: Eleanor could not repeat back her monthly cost. A letter is due; a check-in call is worth it.\n")
    if case.patient_result and case.patient_result.get("callback"):
        L.append(f"Soft flag: Eleanor was promised a call back from a person about: {', '.join(case.patient_result['callback'])}.\n")

    L.append("## Timeline\n")
    for e in case.events:
        L.append(f"- `{e['t'][5:16].replace('T', ' ')}` **{e['kind']}** {e['msg']}")
    L.append("")

    L.append("## Suppliers (ranked by distance from 60625)\n")
    L.append("| # | Supplier | km | Status | Why | Evidence (exact words on the call) |")
    L.append("|---|---|---|---|---|---|")
    for i, s in enumerate(case.suppliers, 1):
        ev = "; ".join(f"{k}: \"{v}\"" for k, v in s.quotes.items())
        L.append(f"| {i} | {s.name} {s.phone} | {s.km} | {s.status} | {s.reason} | {ev} |")
    L.append("")

    o = case.order
    L.append("## Written order\n")
    L.append(f"Status **{o.status}**, owner at the practice: {o.owner or 'none named'}, corrections requested: {o.corrections}.\n")
    if o.fields:
        L.append("Checked fields from the fax: " + ", ".join(f"{k}=`{v}`" for k, v in o.fields.items()) + "\n")
    if o.problems:
        L.append("Problems found: " + " ".join(o.problems) + "\n")

    cost = rules.patient_cost()
    L.append("## Patient\n")
    if case.patient_result:
        r = case.patient_result
        L.append(f"Identity verified: {r['identity']}. Questions asked: {', '.join(r['questions']) or 'none'}. "
                 f"Teach-back passed: {r['understood']}.\n")
    L.append(f"Cost told to Eleanor: about ${cost.start_amount:.2f}/month for {cost.start_months} months, then "
             f"${cost.then_amount:.2f}/month, {cost.months} months max, about ${cost.total:.2f} total. {cost.note}\n")

    s = case.llm.stats
    ungrounded = sum(c["ungrounded_discarded"] for c in case.calls)
    L.append("## AI usage\n")
    L.append(f"- Model requests: {s.requests} live, {s.replayed} replayed from recording, {s.failovers} provider failovers, "
             f"{s.cutoff_retries} cut-off replies asked again")
    L.append(f"- By endpoint: {json.dumps(s.by_endpoint)}")
    L.append(f"- Answers thrown away because the quoted words were not in the transcript: **{ungrounded}**")
    for e in case.events:
        if e["kind"] == "answer.discarded":
            L.append(f"  - {e['msg']}")
    L.append(f"- Transcripts: `transcripts/`; every event: `events.jsonl`\n")
    path = out / "brief.md"
    path.write_text("\n".join(L))
    return path
