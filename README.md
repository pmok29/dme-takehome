# DME coordination prototype

Works Eleanor Martinez's wheelchair case from the brief end to end with no human in the loop. It calls suppliers, chases the written order from Dr. Chen's office, reads and checks the faxed order, matches it with a supplier, tells Eleanor what she'll pay and checks she understood, then confirms delivery. It comes back to a human only through an escalation that names one action and one phone number.

`WRITEUP.md` covers sequencing, architecture (including where the model is and isn't), what the live runs showed, the cut list and next steps.

## Run it

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                   # 37 tests, offline, no key
python -m dme --replay                   # replay the recorded live run: no key, no network

cp .env.example .env                     # add a free NVIDIA and/or Groq key
python -m dme                            # live run, default scenario
python -m dme --scenario wrong_code      # order comes back coded K0004
python -m dme --scenario order_stalls    # practice never signs: escalation on day 7
python -m dme --scenario all_decline     # nobody can serve her: escalation
python -m dme --fast                     # only the 5 nearest suppliers
```

Output goes to `runs/<scenario>/`:

| File | What it is |
|---|---|
| **`brief.md`** | What the care advocate reads. Start here. |
| `transcripts/` | Every call, one file each |
| `events.jsonl` | Every event, timestamped in simulated time |
| `fax_<n>.txt` | Orders faxed in by the practice |
| `referral_<id>.txt` | Referral to each supplier that agreed; the only place her Medicare number appears |
| `llm_cache.json` | The recording that `--replay` uses |

### Models

Three roles, each an ordered fallback list of `provider:model` in `.env` (defaults in `.env.example`):

| Role | Default | Job |
|---|---|---|
| `sim` | NVIDIA Nemotron 3.5 Lightning | Plays the people on the phone (simulator only) |
| `interpret` | NVIDIA Qwen4 35B | Reads each reply: intent, value, exact quote |
| `extract` | Groq gpt-oss-120b | Reads the faxed order into fields |

Providers: `nvidia` and `groq` (both free tiers), `openrouter`, `ollama`, `anthropic`. Requests are rate-limited per provider and fail over to the next endpoint on errors or exhausted quota. A live run takes 40 to 75 requests and 5 to 12 minutes.

## How it works

```
  SUPPLIER TRACK                              ORDER TRACK
  rank directory by distance from 60625       call Sunrise Family Medicine
  call 2 at a time, 5 questions               front desk "will pass it on"   (no named owner)
  rules: reject / commit / call back          +24h: "we never got it"        -> get it to the MA by name
  commit -> referral, verify next day         fax arrives -> model reads it, code checks it
  no confirmation in 48h -> drop, keep going  wrong code -> ask for a correction, once
                 \                              /
                  valid order + confirmed supplier
                  -> supplier gives delivery date
                  -> call Eleanor: verify DOB, explain cost, teach-back
                  -> delivery day: did it arrive?  -> RESOLVED
```

A simulated clock jumps between scheduled tasks, so a week of case work runs in minutes. Calls happen only in business hours.

| Brief's failure mode | What happens |
|---|---|
| Supplier can't serve her | Rejected on the first disqualifying answer, quote saved as evidence. Next supplier. |
| Supplier says yes, then goes silent | Verify call next day; unconfirmed at 48h means dropped and sourcing resumes. No human. |
| Request falls in a hole | Front desk takes it with no owner, so it's followed up next day; on "we never got it", the agent gets it to Dr. Chen's MA by name. |
| Order is wrong | Code checks the code and the description. One correction request, then escalation. |
| Patient goes quiet or confused | Retries, then escalation. Teach-back on cost, checked by code. A question asked a third time gets a promised call back from a person, flagged in the brief. |

## What is mocked

| Thing | Status |
|---|---|
| Phone network | Mocked in `dme/sim.py`: who picks up on which attempt. Text only, no voice. |
| The people | Live models playing roles from hidden facts in `data/world.json`, which the agent never reads (a test checks this). |
| Practice back office and fax | Simulated: the order gets signed and faxed only once the agent routes it to a named person. |
| Supplier directory | The brief's 12 suppliers, verbatim, plus ZIP centroids for distance. |
| Eleanor's DOB, phone, Medicare number | Assumed (not in the brief) and marked in `data/case.json`. The Medicare number is CMS's published sample. |
| Costs | Placeholder amounts. The deductible-then-20% capped-rental logic is real; the inputs need the current Part B deductible and DMEPOS fee schedule. |

## Layout

```
data/                 case.json (intake), suppliers.json (directory), world.json (hidden, simulator only)
dme/rules.py          every decision, no model import
dme/calls.py          what the agent says (templates) and how replies are understood (model + quote check)
dme/casework.py       simulated clock, the two tracks, escalation, event log
dme/sim.py            the simulated world: phones, people, practice, fax
dme/providers.py      model providers, fallback, rate limits, record/replay
dme/casebrief.py      the care advocate's brief
tests/                rules, grounding, repetition, providers, and full offline runs of all four scenarios
```
