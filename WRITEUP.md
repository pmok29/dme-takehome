# Writeup

## Sequencing

The brief's hardest line is "comes back to a human only when it genuinely has to", which you can't judge unless the whole loop closes. So I built every stage thin and put the depth in one place: **the system never acts on something nobody said.** On a case that runs unattended, the dangerous failure isn't a missed call. It's a confident mistake: committing Eleanor to a supplier who never said yes, or passing a K0004 order downstream where it becomes a denial weeks later.

1. **Rules** (`rules.py` and tests): can this supplier serve her, is this order billable, how long silence is tolerated, what she owes, when a human is needed. None of these depend on a model.
2. **The call engine**: fixed agent lines, a model that reads each reply and must quote the words it relied on, and a code check of that quote.
3. **The simulated world**: the people on the phone are live models playing roles from hidden facts, so understanding is tested against replies I didn't write.
4. **The case loop**: simulated clock, two tracks, escalation. Then the care advocate's brief, then live runs.

Production systems shaped the design. Infinitus limits its voice agent to approved responses; Hippocratic AI verifies identity before sharing health information; Parachute Health treats confirmed delivery, not scheduling, as the end of an order. This prototype does all three.

## Technology and architecture

Python, Pydantic, the OpenAI-compatible API and the Anthropic SDK. No framework, no database.

**Where the model is, and where it is kept out:**

| The model does | Code decides (`rules.py`, no model import) |
|---|---|
| Reads each reply on a call: intent, value, exact quote | Whether a supplier can serve her; every timer and retry |
| Reads the faxed order into fields, each with a quote | Whether the order is billable: code, description, signature, date, quantity |
| Plays the people on the phone (simulator only) | What she owes, what may be said to whom, when to escalate |

Four rules hold that line:

1. **The agent never improvises.** Every sentence it says is a template picked by code, so it can't promise a date, quote a price or share her details on its own. Speaking costs no model request, and every possible line is reviewable in `calls.py`.
2. **Every fact needs a quote, and code checks it.** If the quoted words aren't in the transcript or fax, or don't support the value, the answer is discarded as unknown. Unknown costs a callback; a made-up "yes" costs a week.
3. **Minimum necessary disclosure.** Suppliers hear name, ZIP, insurance and item. Her Medicare number goes only on the referral to the supplier that agreed to take the order. Eleanor hears nothing until her date of birth checks out, and that check runs on her words, not the model's reading of them.
4. **Never the same answer three times.** The agent says a thing at most twice, then moves on: a supplier's question is left unknown, and Eleanor is promised a call back from a person.

Supporting choices: models are swappable per role (any OpenAI-compatible host, so open-weight models can be self-hosted, which matters for health data; or Claude). Every model response is recorded, so `--replay` reruns a case with no network. Handoff text is built by code, so it works with every provider down. Timed tasks on a heap stand in for a durable workflow engine (Temporal in production).

## What the live runs showed

All four scenarios ran on free open-weight models; nothing was paid for.

| Scenario | Outcome | Requests | Answers discarded |
|---|---|---|---|
| default (recorded) | Silent supplier dropped at 48h, order routed to the MA by name, resolved | 66 | 0 |
| wrong_code | K0004 caught, one correction, resolved | 71 | 0 |
| order_stalls | Escalated on day 7: call Dr. Chen directly | 38 | 1 |
| all_decline | Escalated after all 12 suppliers ruled out | 63 | 0 |

order_stalls and all_decline last completed one code change earlier: their reruns on the final code hit both free tiers' daily limits and stopped with the designed "providers down" escalation. The discarded answer was the model returning "no direct line" as the order's owner, with a quote nobody said; the check caught it. On the recorded run NVIDIA rate-limited the interpreter, so it failed over to Groq's qwen3.8-27b.

Live runs found what offline tests couldn't, and each finding changed the design: a supplier demanding her Medicare ID got the same line five times, and Eleanor got the same cost paragraph three times when asking about billing (rule 4); a digit-based DOB check failed on "April twelfth, nineteen fifty-four" (spoken-number parsing); Groq's free tier caps at about 100 requests per model per day, so volume moved to NVIDIA; and reasoning models sometimes spent the whole token budget thinking or stopped mid-number ("extension 2" for 214), so a cut-off reply now gets one retry with more room. The last round caught wording faults: "anything else I can note?" got "I can't share that by phone", and Eleanor checking the delivery day was graded as a cost read-back; the date is now checked by code too.

## The cut list

- **Voice and real telephony.** Calls are text; turn-taking, phone trees and speech-to-text errors on names are untouched. `sim.py` is the seam.
- **Resume after a crash.** Everything goes to `events.jsonl`, but nothing reads it back.
- **Many cases at once** for one care advocate.
- **Real fee schedule and Medicare enrollment checks.** Cost inputs are placeholders; the directory is trusted as enrolled.
- **An evaluation harness.** The quote check stops fabrications, but I haven't measured how often each model misses facts.
- **Natural speech.** Templates are safe and reviewable but stiff.
- **Eleanor's questions skip the quote check.** Sorting what she asked (cost, billing, delivery) is a model label with no quote behind it. A wrong label only picks the wrong approved answer, never a decision; the cost read-back is still checked by code. The fix is routing her questions through the same path as every other reply.

## What's next

**One more day.** An evaluation script: every persona several times per model, reporting correct decisions, dangerous commits and discarded answers, so open-weight vs Claude becomes a table. Then one real voice call (Pipecat or Vapi, a person playing the supplier), then resume from the event log.

**Two weeks.** Temporal for timers that survive deploys and for human approvals. A supplier-facts store across cases (who answers, who delivers, who goes quiet after a yes), which turns distance ranking into a ranking that predicts delivery. A care-advocate queue. A second equipment type to prove the rules aren't wheelchair-shaped. The eval run on every prompt change. Once there are enough logged calls, a small fine-tuned model to read replies, with the quote check unchanged.

Order: measure first, then real voice because it breaks assumptions, then durability, then the reliability data because it compounds.
