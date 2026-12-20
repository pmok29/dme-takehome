"""python -m dme [--scenario NAME] [--fast] [--replay]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from . import casebrief
from .providers import ModelClient
from .casework import Coordinator
from .sim import SCENARIOS, World

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Work Eleanor Martinez's wheelchair case end to end.")
    ap.add_argument("--scenario", default="default", choices=list(SCENARIOS))
    ap.add_argument("--fast", action="store_true", help="only the 5 nearest suppliers")
    ap.add_argument("--replay", action="store_true", help="replay a recorded run: no network, no key, no cost")
    ap.add_argument("--out", type=Path, help="output folder (default runs/<scenario>)")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")

    out = a.out or ROOT / "runs" / a.scenario
    out.mkdir(parents=True, exist_ok=True)
    if not a.replay:
        for old in list((out / "transcripts").glob("*.txt")) + list(out.glob("fax_*.txt")):
            old.unlink()
        (out / "llm_cache.json").unlink(missing_ok=True)
    llm = ModelClient(out / "llm_cache.json", replay=a.replay)
    print(f"Scenario '{a.scenario}': {SCENARIOS[a.scenario]}\n")
    case = Coordinator(ROOT / "data", World(ROOT / "data", a.scenario), llm, out, fast=a.fast)
    try:
        case.run()
    finally:
        llm.save()
        brief = casebrief.write(case, out)
    print(f"\n{case.status}. Brief: {brief}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
