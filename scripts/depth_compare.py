#!/usr/bin/env python3
"""Compare the predictions of `ocak depth-probe` runs with llama.cpp or with each other, by context depth.

  depth_compare.py ref URL probe.json ref.json     ask a running llama-server for the same positions
  depth_compare.py cmp ref.json probe.json ...     per depth: mean loss on the real next token, KL and top-1 agreement
"""
import json, math, sys, urllib.request


def ref(url, probe, out):
    d = json.load(open(probe))
    probes = []
    for p in d["probes"]:
        body = {"prompt": d["tokens"][: p["pos"] + 1], "n_predict": 1, "n_probs": 200, "temperature": 0,
                "cache_prompt": True, "return_tokens": True}
        r = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"content-type": "application/json"})
        r = json.loads(urllib.request.urlopen(r, timeout=3600).read())
        if not r.get("completion_probabilities"):  # it predicts the end of the text there
            continue
        top = [(t["id"], t["logprob"]) for t in r["completion_probabilities"][0]["top_logprobs"]]
        nll = [-l for i, l in top if i == d["tokens"][p["pos"] + 1]]
        probes.append({"pos": p["pos"], "nll": nll[0] if nll else None, "top": top})
    json.dump({"tokens": d["tokens"], "probes": probes}, open(out, "w"))


def cmp(ref, others):
    r = {p["pos"]: p for p in json.load(open(ref))["probes"]}
    for o in others:
        groups = []
        for p in json.load(open(o))["probes"]:
            if not groups or p["pos"] != groups[-1][-1]["pos"] + 1:
                groups.append([])
            groups[-1].append(p)
        print(o)
        for g in groups:
            kl, top1, nr, no, n = 0.0, 0, 0.0, 0.0, 0
            g = [p for p in g if p["pos"] in r]
            if not g:
                continue
            for p in g:
                q = r[p["pos"]]
                a, b = dict(map(tuple, q["top"])), dict(map(tuple, p["top"]))
                floor = min(b.values())
                kl += sum(math.exp(x) * (x - b.get(i, floor)) for i, x in a.items())
                top1 += q["top"][0][0] == p["top"][0][0]
                if q["nll"] is not None and p["nll"] is not None:
                    nr, no, n = nr + q["nll"], no + p["nll"], n + 1
            print(f"  {g[0]['pos']:>7} tokens: KL {kl / len(g):.4f}  same top-1 {top1}/{len(g)}  loss {no / max(n, 1):.3f} (ref {nr / max(n, 1):.3f})")


if len(sys.argv) >= 5 and sys.argv[1] == "ref":
    ref(*sys.argv[2:5])
elif len(sys.argv) >= 4 and sys.argv[1] == "cmp":
    cmp(sys.argv[2], sys.argv[3:])
else:
    sys.exit(__doc__)
