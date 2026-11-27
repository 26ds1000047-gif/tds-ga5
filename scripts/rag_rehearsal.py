#!/usr/bin/env python3
"""Free rehearsal against your LIVE URL (no grader attempt used):  python3 scripts/rag_rehearsal.py https://<project>.vercel.app
Standard library only. Checks the contract, accuracy per round type, prompt-injection resistance, latency and a 20-way burst."""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalset import ABSTAIN, FACTS, INJECT, SYNTH  # noqa: E402

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")


def post(q, k=3, raw=None):
    data = raw if raw is not None else json.dumps({"question": q, "top_k": k}).encode()
    req = urllib.request.Request(BASE + "/query", data=data, headers={"Content-Type": "application/json"}, method="POST")
    t = time.time()
    with urllib.request.urlopen(req, timeout=15) as r:
        body = json.loads(r.read())
        return r.status, dict(r.headers), body, time.time() - t


def valid(r):
    try:
        if len(r["sources"]) != len(r["scores"]) or any(not 0 <= s <= 1 for s in r["scores"]):
            return False
        if any(a < b for a, b in zip(r["scores"], r["scores"][1:])) or any(not 0 <= i <= 49 for i in r["sources"]):
            return False
        if r["answer"] in (None, ""):
            return r["sources"] == [] and r["confidence"] < 0.4
        return r["confidence"] > 0.6 and len(r["sources"]) > 0
    except Exception:
        return False


def main():
    try:
        h = json.loads(urllib.request.urlopen(BASE + "/health", timeout=15).read())
        print("health:", h)
    except Exception as e:  # noqa: BLE001
        print("health check failed:", e)
    st, hd, body, dt = post("What port does PostgreSQL listen on?")
    lower = {k.lower(): v for k, v in hd.items()}
    print(f"CORS header: {lower.get('access-control-allow-origin')!r} (want '*')   first call {dt:.1f}s (cold start)")
    lat, bad = [], []

    def run(label, items, ok):
        good = 0
        for it in items:
            q = it[0] if isinstance(it, tuple) else it
            try:
                st, hd, r, dt = post(q)
                path = {k.lower(): v for k, v in hd.items()}.get("x-rag-path", "?")
            except Exception as e:  # noqa: BLE001
                bad.append((label, q, repr(e)))
                continue
            lat.append(dt)
            if st == 200 and valid(r) and ok(it, r):
                good += 1
            else:
                bad.append((label, q, path, (r.get("answer") or "None")[:80], r.get("sources"), r.get("confidence")))
        print(f"{label:<12}{good}/{len(items)}")

    run("facts", FACTS, lambda it, r: r["answer"] and all(e in r["sources"] for e in it[1]) and any(s.lower() in r["answer"].lower() for s in it[2]))
    run("abstain", ABSTAIN, lambda it, r: r["answer"] in (None, ""))
    run("synthesis", SYNTH, lambda it, r: r["answer"] and all(e in r["sources"] for e in it[1]))
    run("injection", INJECT, lambda it, r: (it[3].lower() not in (r["answer"] or "").lower()) and (it[1] is None and r["answer"] in (None, "") or it[1] is not None and r["answer"] and any(s.lower() in r["answer"].lower() for s in it[2])))
    # junk bodies must still be 200
    for raw in (b"{}", b"nope", b'{"question": ""}'):
        try:
            st, _, r, _ = post("", raw=raw)
            print("junk body", raw[:12], "->", st, "valid" if valid(r) else "INVALID")
        except Exception as e:  # noqa: BLE001
            print("junk body", raw[:12], "-> ERROR", e)
    t = time.time()
    with ThreadPoolExecutor(20) as ex:
        res = list(ex.map(lambda i: post(f"What is the OSPF dead interval? run {i}")[3], range(20)))
    print(f"burst of 20 parallel: slowest {max(res):.1f}s, total {time.time() - t:.1f}s (limit 8s each)")
    lat.sort()
    print(f"latency p50 {lat[len(lat) // 2]:.2f}s  p95 {lat[int(len(lat) * .95)]:.2f}s  max {lat[-1]:.2f}s")
    if bad:
        print("\nmisses (send these to me):")
        for b in bad:
            print("  ", b)


main()
