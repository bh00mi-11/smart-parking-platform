"""python -m backend.simulator.cli generate|live|load   (run from the repo root)"""
import argparse
import csv
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .engine import Simulator

OUT_DEFAULT = Path(__file__).resolve().parents[1] / "sim_out"


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def generate(a):
    sim, t = Simulator(seed=a.seed), _t(a.start)
    end = t + timedelta(days=a.days)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_up = n_ck = 0
    with open(out / "occupancy.jsonl", "w") as fo, open(out / "checkins.jsonl", "w") as fc, \
            open(out / "truth.csv", "w", newline="") as ft:
        w = None
        while t < end:
            ups, cks, trs = sim.step(t, a.step_min)
            fo.writelines(json.dumps(u) + "\n" for u in ups)
            fc.writelines(json.dumps(c) + "\n" for c in cks)
            if w is None:
                w = csv.DictWriter(ft, fieldnames=list(trs[0]))
                w.writeheader()
            w.writerows(trs)
            n_up, n_ck = n_up + len(ups), n_ck + len(cks)
            t += timedelta(minutes=a.step_min)
    print(f"wrote {n_up} occupancy rows, {n_ck} check-ins, truth.csv to {out}")


def live(a):
    import httpx
    sim = Simulator(seed=a.seed)
    t = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    t -= timedelta(minutes=t.minute % 5)
    with httpx.Client(base_url=a.api, timeout=10) as c:
        while True:
            ups, cks, _ = sim.step(t, 5)
            c.post("/occupancy/batch", json=ups).raise_for_status()
            if cks:
                c.post("/checkins/batch", json=cks).raise_for_status()
            print(t.isoformat(), len(ups), "updates", len(cks), "check-ins", flush=True)
            t += timedelta(seconds=a.speed)
            time.sleep(a.interval)


def load(a):
    import httpx
    d = Path(a.out_dir)
    with httpx.Client(base_url=a.api, timeout=60) as c:
        for name, path in (("occupancy", "/occupancy/batch?broadcast=false"), ("checkins", "/checkins/batch")):
            rows = [json.loads(x) for x in open(d / f"{name}.jsonl")]
            for i in range(0, len(rows), 2000):
                c.post(path, json=rows[i:i + 2000]).raise_for_status()
            print("loaded", len(rows), name)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--start", default="2026-11-01")
    g.add_argument("--days", type=int, default=14)
    g.add_argument("--step-min", type=int, default=5)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out-dir", default=str(OUT_DEFAULT))
    g.set_defaults(fn=generate)
    v = sub.add_parser("live")
    v.add_argument("--api", default="http://localhost:8000")
    v.add_argument("--seed", type=int, default=42)
    v.add_argument("--interval", type=float, default=2.0, help="real seconds between ticks")
    v.add_argument("--speed", type=int, default=300, help="simulated seconds per tick")
    v.set_defaults(fn=live)
    l = sub.add_parser("load")
    l.add_argument("--api", default="http://localhost:8000")
    l.add_argument("--out-dir", default=str(OUT_DEFAULT))
    l.set_defaults(fn=load)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
