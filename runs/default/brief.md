# Case brief: Eleanor Martinez, Standard manual wheelchair (K0001)

**Status: RESOLVED** after 8.3 days of simulated time, 11 answered calls, 13 dials. Scenario: `default`.

## What needs you

Nothing. The case ran without a human.

## Timeline

- `01-11 08:00` **case.opened** Eleanor Martinez, Standard manual wheelchair (K0001), ZIP 60625
- `01-11 09:00` **supplier.no_answer** Prairie State Medical Supply (2.8 km): no answer, retry Mon 12:00
- `01-11 09:00` **supplier.committed** Belmont Medical Equipment: Meets every requirement; delivery in about 4 days. Referral faxed. Verify Tue 09:00, silence tripwire at +48h.
- `01-11 09:00` **order.unclear** Could not get a clear status
- `01-12 09:00` **supplier.verify_no_answer** Belmont Medical Equipment: no answer to the follow-up; retry Tue 12:00
- `01-12 09:00` **order.lost** Practice has no record of the request. Routed to: Priya, (312) 555-0198 ext 214
- `01-12 09:00` **order.routed** Request is with a named person: Priya, (312) 555-0198 ext 214
- `01-12 12:00` **supplier.verify_no_answer** Belmont Medical Equipment: no answer to the follow-up; retry Tue 15:00
- `01-12 15:00` **supplier.verify_no_answer** Belmont Medical Equipment: no answer to the follow-up; retry Wed 09:00
- `01-13 09:00` **supplier.dropped** Belmont Medical Equipment: Said yes, then no confirmation within 48h. Sourcing resumes, no human needed.
- `01-13 09:00` **order.in_progress** In progress; owner: Priya
- `01-13 09:00` **supplier.rejected** Prairie State Medical Supply: Not accepting new Original Medicare patients.
- `01-13 09:00` **supplier.rejected** Northside CarePlus Equipment: No standard manual wheelchair (K0001) available.
- `01-13 10:00` **supplier.committed** Halsted Home Health Supply: Meets every requirement; delivery in about 5 days. Referral faxed. Verify Thu 10:00, silence tripwire at +48h.
- `01-13 11:00` **order.valid** Signed order received and checked: K0001, Standard manual wheelchair, signed by Sarah Chen, MD
- `01-14 10:00` **supplier.confirmed** Halsted Home Health Supply confirmed: "Yes, we received the referral for Eleanor Martinez."
- `01-14 10:00` **delivery.scheduled** Halsted Home Health Supply delivers Tuesday 19 Jan, morning. Order faxed with code K0001.
- `01-14 11:00` **patient.no_answer** Eleanor did not answer (attempt 1); retry
- `01-14 15:00` **patient.informed** Eleanor told delivery date and cost (~$30/mo for 9 months, then ~$6/mo). Questions: confirm. Teach-back passed.
- `01-19 16:00` **case.resolved** Eleanor confirms the wheelchair arrived. Claim can go out with K0001 matching the order.
- `01-19 16:00` **case.closed** RESOLVED

## Suppliers (ranked by distance from 60625)

| # | Supplier | km | Status | Why | Evidence (exact words on the call) |
|---|---|---|---|---|---|
| 1 | Prairie State Medical Supply (773) 555-0211 | 2.8 | rejected | Not accepting new Original Medicare patients. | accepting_medicare: "No, we're not accepting new Original Medicare Part B patients at this time." |
| 2 | Belmont Medical Equipment (773) 555-0447 | 2.8 | dropped | Said yes, then no confirmation within 48h. | accepting_medicare: "Yes, we are accepting new Original Medicare Part B patients."; has_k0001: "Yes, we have standard manual wheelchairs with HCPCS code K0001 available now."; serves_area: "Yes, we deliver to ZIP 60625 near North Damen Avenue."; lead_days: "About 4 days once we have the signed order."; will_take_order: "Yes, absolutely." |
| 3 | Northside CarePlus Equipment (773) 555-0288 | 3.3 | rejected | No standard manual wheelchair (K0001) available. | accepting_medicare: "Yes, we are."; has_k0001: "No, we don't have those available right now." |
| 4 | Halsted Home Health Supply (773) 555-0356 | 5.4 | confirmed | Meets every requirement; delivery in about 5 days. | accepting_medicare: "Yes, we accept new Original Medicare Part B patients."; has_k0001: "Yes, we have the K0001 wheelchair available now."; serves_area: "Yes, we deliver to ZIP 60625."; lead_days: "About 5 days once we receive the signed order."; will_take_order: "Yes, we'll take the order once we receive the referral." |
| 5 | Lakeshore Home Medical Equipment (312) 555-0142 | 6.8 | untried |  |  |
| 6 | Lincoln Park DME Services (312) 555-0468 | 6.8 | untried |  |  |
| 7 | Evanston Home Medical (847) 555-0533 | 9.4 | untried |  |  |
| 8 | Windy City Mobility & DME (312) 555-0177 | 10.3 | untried |  |  |
| 9 | Midwest Mobility Solutions (847) 555-0402 | 11.1 | untried |  |  |
| 10 | ChicagoLand Durable Medical (312) 555-0301 | 13.6 | untried |  |  |
| 11 | South Loop Medical Supply (312) 555-0490 | 13.6 | untried |  |  |
| 12 | Roosevelt Medical Supply Co (312) 555-0319 | 13.8 | untried |  |  |

## Written order

Status **valid**, owner at the practice: Priya, corrections requested: 0.

Checked fields from the fax: beneficiary_name=`Eleanor Martinez`, order_date=`2027-01-13`, item_description=`Standard manual wheelchair`, hcpcs_code=`K0001`, quantity=`1`, practitioner_name=`Sarah Chen, MD`, practitioner_npi=`1234567890`, signed=`True`

## Patient

Identity verified: True. Questions asked: confirm. Teach-back passed: True.

Cost told to Eleanor: about $30.00/month for 9 months, then $6.00/month, 13 months max, about $304.40 total. PLACEHOLDER amounts; logic is deductible first, then 20% of the allowed rental, month by month.

## AI usage

- Model requests: 64 live, 0 replayed from recording, 0 provider failovers, 2 cut-off replies asked again
- By endpoint: {"nvidia:nvidia/nemotron-3.5-lightning-30b-a3b": 33, "nvidia:qwen/qwen4-35b-a3b": 30, "groq:openai/gpt-oss-120b": 1}
- Answers thrown away because the quoted words were not in the transcript: **0**
- Transcripts: `transcripts/`; every event: `events.jsonl`
