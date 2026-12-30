#!/usr/bin/env python3
"""Build ring_view.html: one offline page an analyst with no graph training can read in 30 seconds.

Each flagged group opens with one sentence saying why it is suspicious, then the picture, the timeline and the next check.

Usage: python scripts/build_ring_view.py --input testcases/applications.csv --output ring_view.html
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import extract_v4_features_and_rings  # noqa: E402
from src.graph_builder import build_graph_with_context  # noqa: E402

KINDS = {
    # field: (type, singular, plural, weight when choosing the headline)
    "payout_account_hash": ("payout", "bank account", "bank accounts", 3.0),
    "sim_hash": ("sim", "mobile number", "mobile numbers", 2.0),
    "device_id": ("device", "phone or computer", "phones or computers", 1.6),
}
NEXT_CHECK = {
    "payout": "Ask the bank whose name is on the shared account. It should match the borrower.",
    "sim": "Call the shared number and ask for each borrower by name.",
    "device": "Ask each borrower for a live selfie from their own phone.",
    "person": "Compare the ID documents. Small spelling and birth-date changes suggest one person.",
    "chain": "Start with the most-shared account, phone or number, and check those borrowers first.",
    "branch": "Ask the bank branch whether these accounts were opened together.",
}


def rupees(amount: int) -> str:
    """Indian digit grouping: 475521 -> ₹4,75,521."""
    s = str(int(amount))
    head, tail = s[:-3], s[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join(parts + [tail])


def duration(hours: float) -> str:
    if hours < 1:
        return f"{max(1, round(hours * 60))} minutes"
    if hours < 48:
        return f"{round(hours)} hour{'s' if round(hours) != 1 else ''}"
    return f"{round(hours / 24)} days"


def busiest_day(times):
    """(count, hours) of the fullest 24-hour window."""
    times = sorted(times)
    best = (0, 0.0)
    for i, start in enumerate(times):
        inside = [t for t in times[i:] if (t - start).total_seconds() <= 86400]
        best = max(best, (len(inside), -(inside[-1] - start).total_seconds() / 3600))
    return best[0], -best[1]


def explain(rows, members, clones, branch_nodes):
    """Return (headline, reasons, next check), strongest fact first."""
    size = len(members)
    hubs, reused = [], []
    for field, (kind, one, many, weight) in KINDS.items():
        counts = Counter(rows[i][field] for i in members)
        top = max(counts.values())
        shared = sum(1 for c in counts.values() if c >= 2)
        if shared:
            reused.append((kind, one, many, shared, top))
            hubs.append((weight * math.log(top), top, kind, one))
    if clones:
        top = sum(len(c) for c in clones)
        hubs.append((2.6 * math.log(top / len(clones)), top, "person", ""))
    in_branch = sum(1 for i in members if i in branch_nodes)

    hubs = sorted((h for h in hubs if h[1] >= 5 or h[1] * 2 >= size), reverse=True)
    if hubs:
        _, top, kind, one = hubs[0]
        everyone = f"All {size}" if top == size else f"{top} of these {size}"
        headline = {
            "payout": f"{everyone} loans would be paid into the same bank account.",
            "sim": f"{everyone} applications use the same mobile number.",
            "device": f"{everyone} applications were made on the same phone or computer.",
            "person": f"{everyone} applications look like {'one person' if len(clones) == 1 else f'just {len(clones)} people'} "
                      "using slightly different names.",
        }[kind]
    elif reused:
        kind = "chain"
        kinds = [f"{n} {one if n == 1 else many}" for _, one, many, n, _ in reused]
        listed = kinds[0] if len(kinds) == 1 else ", ".join(kinds[:-1]) + " and " + kinds[-1]
        headline = f"{size} applications are linked by re-using {listed}."
    else:
        kind = "branch" if in_branch else "person"
        headline = (f"{in_branch} applications to one bank branch arrived almost together." if in_branch
                    else f"{size} applications re-use near-identical names and birth dates.")

    reasons = []
    if kind == "person" and clones:
        names = sorted({rows[i]["name"] for i in max(clones, key=lambda c: (len(c), -min(c)))})[:3]
        reasons.append("One identity appears as " + ", ".join(names) + ".")
    for rk, one, many, n, top in reused:
        if hubs and rk == kind and n == 1:
            continue
        reasons.append(f"One {one} is used by {top} applications." if n == 1 else
                       f"{n} {many} are each used by 2{f' to {top}' if top > 2 else ''} applications.")
    if clones and kind != "person":
        n = sum(len(c) for c in clones)
        reasons.append(f"{n} applications nearly match another one on name and birth date.")
    count, hours = busiest_day([dt.datetime.fromisoformat(rows[i]["ts"].replace("Z", "")) for i in members])
    if count >= 3:
        reasons.append(f"{'All' if count == size else count} arrived within {duration(hours)}.")
    if in_branch >= 5 and kind != "branch":
        reasons.append(f"{in_branch} are paid to one bank branch within 3 hours, far above its usual rate.")
    if kind == "chain" and len(reasons) < 4:
        reasons.append("Each item is shared by only a few people, which hides the link when applications are checked one by one.")
    return headline, reasons[:4], NEXT_CHECK[kind]


def layout(nodes, edges):
    """Deterministic positions inside a 700 x 400 box; connected groups are packed on a grid."""
    g = nx.Graph()
    g.add_nodes_from(n["id"] for n in nodes)
    g.add_edges_from((e["source"], e["target"]) for e in edges)
    comps = sorted((sorted(c) for c in nx.connected_components(g)), key=lambda c: (-len(c), c[0]))
    singles = [c[0] for c in comps if len(c) == 1]
    comps = [c for c in comps if len(c) > 1]
    pos, height = {}, 400 - (34 if singles else 0)
    # Wide rows whose heights and widths follow the number of nodes
    rows_, total = [], sum(math.sqrt(len(c)) for c in comps) or 1
    per_row = total if len(comps) <= 2 else total / max(1, round(math.sqrt(len(comps) / 1.8)))
    row, acc = [], 0.0
    for c in comps:
        if row and acc + math.sqrt(len(c)) / 2 > per_row:
            rows_.append(row)
            row, acc = [], 0.0
        row.append(c)
        acc += math.sqrt(len(c))
    if row:
        rows_.append(row)
    row_weight = [max(math.sqrt(len(c)) for c in r) for r in rows_]
    y0 = 0.0
    for r, rw in zip(rows_, row_weight):
        h = height * rw / sum(row_weight)
        width_sum, x0 = sum(math.sqrt(len(c)) for c in r), 0.0
        for c in r:
            w = 700 * math.sqrt(len(c)) / width_sum
            sub = g.subgraph(c)
            raw = nx.kamada_kawai_layout(sub, pos=nx.circular_layout(sub)) if len(c) > 2 else nx.circular_layout(sub)
            xs, ys = [p[0] for p in raw.values()], [p[1] for p in raw.values()]
            for n, p in raw.items():
                fx = (p[0] - min(xs)) / (max(xs) - min(xs)) if max(xs) - min(xs) > 1e-6 else 0.5
                fy = (p[1] - min(ys)) / (max(ys) - min(ys)) if max(ys) - min(ys) > 1e-6 else 0.5
                pos[n] = (x0 + 26 + fx * (w - 52), y0 + 22 + fy * (h - 52))
            x0 += w
        y0 += h
    for k, n in enumerate(singles):
        pos[n] = (700 * (k + 1) / (len(singles) + 1), 384)
    return {n: (round(float(x), 1), round(float(y), 1)) for n, (x, y) in pos.items()}


def build_ring_payloads(rows, scores, explanations):
    graph, _, aux = build_graph_with_context(rows)
    payloads = []
    for exp in sorted(explanations, key=lambda x: (-x["risk_score"], -x["size"], x["ring_id"])):
        members = exp["member_indices"]
        look_alike = nx.Graph((a, b) for a, b, d in graph.subgraph(members).edges(data=True)
                              if "fuzzy_identity" in d["rel_types"])
        clones = sorted((sorted(c) for c in nx.connected_components(look_alike)), key=lambda c: c[0])

        nodes = [{"id": f"a{i}", "type": "app", "size": 1,
                  "detail": f"{rows[i]['application_id']}: {rows[i]['name']}, born {rows[i]['dob']}, PIN {rows[i]['pin_code']}, "
                            f"asked for {rupees(float(rows[i]['amount']))} on {rows[i]['ts'].replace('T', ' ')[:16]}, "
                            f"fraud score {scores[i]:.2f}"} for i in members]
        edges, groups = [], defaultdict(list)
        for field, (kind, one, _, _) in KINDS.items():
            for i in members:
                groups[(kind, one, rows[i][field])].append(i)
        for n, c in enumerate(clones):
            groups[("person", "look-alike identity", str(n))] = c
        for k, ((kind, one, value), who) in enumerate(groups.items()):
            if len(who) < 2:
                continue
            shown = rows[who[0]]["name"] if kind == "person" else f"…{value[-6:]}"
            nodes.append({"id": f"e{k}", "type": kind, "size": len(who),
                          "detail": f"{one[0].upper() + one[1:]} {shown}: linked to {len(who)} applications in this group"})
            edges += [{"source": f"a{i}", "target": f"e{k}", "type": kind} for i in who]
        pos = layout(nodes, edges)
        for n in nodes:
            n["x"], n["y"] = pos[n["id"]]

        # Label the three biggest links, and never two labels on top of each other
        placed = []
        for n in sorted((n for n in nodes if n["type"] != "app"), key=lambda n: (-n["size"], n["id"])):
            if len(placed) < 3 and n["size"] >= 4 and all(abs(n["x"] - x) > 95 or abs(n["y"] - y) > 24 for x, y in placed):
                n["label"] = {"payout": "1 account", "sim": "1 mobile number", "device": "1 phone",
                              "person": "1 person?"}[n["type"]] + f" → {n['size']} loans"
                placed.append((n["x"], n["y"]))

        headline, reasons, check = explain(rows, members, clones, aux["branch_burst_nodes"])
        times = sorted(dt.datetime.fromisoformat(rows[i]["ts"].replace("Z", "")) for i in members)
        payloads.append({
            "id": exp["ring_id"], "size": exp["size"], "level": "High" if exp["risk_score"] >= 0.55 else "Medium",
            "score": round(float(exp["risk_score"]), 2), "money": rupees(exp["exposure_inr"]),
            "span": duration((times[-1] - times[0]).total_seconds() / 3600),
            "headline": headline, "reasons": reasons, "check": check, "nodes": nodes, "edges": edges,
            "times": [t.isoformat() for t in times],
        })
    return payloads


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ring view: who is applying together?</title>
<style>
  :root { --bg:#f6f7f9; --panel:#fff; --line:#d9dee5; --text:#16202c; --muted:#566273; --bad:#b3261e; --warn:#8a5a00;
          --payout:#c62828; --sim:#1565c0; --device:#b26a00; --person:#6a3fb5; --app:#8994a3; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.45 system-ui,"Segoe UI",Roboto,sans-serif;
         display:grid; grid-template-columns:270px 1fr; min-height:100vh; }
  nav { background:var(--panel); border-right:1px solid var(--line); padding:16px 12px; height:100vh; overflow-y:auto; position:sticky; top:0; }
  nav h2 { font-size:15px; margin:0 4px 2px; } nav p { margin:0 4px 12px; color:var(--muted); font-size:13px; }
  nav button { display:block; width:100%; text-align:left; font:inherit; font-size:13px; color:inherit; background:none;
               border:1px solid transparent; border-radius:8px; padding:9px 10px; cursor:pointer; }
  nav button:hover { background:#eef1f5; } nav button[aria-current=true] { background:#fdeceb; border-color:#e9b3af; }
  nav b { display:flex; justify-content:space-between; gap:8px; font-size:14px; } nav small { color:var(--muted); }
  main { padding:20px 26px; max-width:1180px; }
  .tag { display:inline-block; padding:3px 10px; border-radius:99px; font-size:13px; font-weight:600; color:#fff; background:var(--bad); }
  .tag.Medium { background:var(--warn); } .tag.done { background:#3b4654; }
  h1 { font-size:27px; line-height:1.25; margin:10px 0 6px; max-width:30em; }
  .sub { margin:0 0 16px; font-size:16px; color:var(--muted); } .sub b { color:var(--text); }
  .cols { display:grid; grid-template-columns:minmax(0,1.75fr) minmax(250px,1fr); gap:16px; }
  section { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
  h3 { margin:0 0 8px; font-size:15px; } ul { margin:0 0 14px; padding-left:18px; } li { margin-bottom:6px; }
  svg { width:100%; display:block; } svg g { cursor:pointer; } svg text { font-size:13px; font-weight:600; fill:var(--text); paint-order:stroke; stroke:#fff; stroke-width:4px; }
  .legend { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:13px; color:var(--muted); }
  .legend i { display:inline-block; width:11px; height:11px; border-radius:3px; margin-right:5px; vertical-align:-1px; }
  #detail { min-height:42px; margin:8px 0 0; font-size:13px; } .check { border-left:4px solid var(--sim); padding:2px 0 2px 10px; margin:0 0 14px; }
  .actions { display:flex; gap:8px; } .actions button { flex:1; font:inherit; font-weight:600; padding:9px; border-radius:8px; border:1px solid var(--line); background:#fff; color:var(--text); cursor:pointer; }
  .actions .hold { background:var(--bad); border-color:var(--bad); color:#fff; } .note { font-size:12px; color:var(--muted); margin:6px 0 0; }
  button:focus-visible, svg g:focus-visible { outline:3px solid #1565c0; outline-offset:2px; }
  @media (max-width:900px) { body { grid-template-columns:1fr; } nav { height:auto; max-height:220px; position:static; border-right:0; border-bottom:1px solid var(--line); } .cols { grid-template-columns:1fr; } main { padding:16px; } h1 { font-size:22px; } }
</style>
</head>
<body>
<nav><h2>Suspicious groups: <span id="count"></span></h2><p>Most serious first</p><div id="list"></div></nav>
<main>
  <span class="tag" id="tag"></span>
  <h1 id="headline"></h1>
  <p class="sub"><b id="size"></b> asking for <b id="money"></b> in total, over <b id="span"></b>.</p>
  <div class="cols">
    <section>
      <h3>What they share</h3>
      <svg id="graph" viewBox="0 0 700 410" role="img" aria-label="Applications joined to the accounts, phones, numbers and identities they share"></svg>
      <div class="legend"><span><i style="background:var(--app);border-radius:50%"></i>Loan application</span><span><i style="background:var(--payout)"></i>Same bank account</span><span><i style="background:var(--sim)"></i>Same mobile number</span><span><i style="background:var(--device)"></i>Same phone or computer</span><span><i style="background:var(--person)"></i>Look-alike name and birth date</span></div>
      <p id="detail"></p>
    </section>
    <section>
      <h3>Why we flagged it</h3><ul id="reasons"></ul>
      <h3>When they applied</h3><svg id="time" viewBox="0 0 320 74" role="img" aria-label="Application times"></svg>
      <h3 style="margin-top:12px">Check this first</h3><p class="check" id="check"></p>
      <div class="actions"><button class="hold" id="hold">Hold these loans</button><button id="clear">Looks honest</button></div>
      <p class="note">Demo: your choice is shown here only and is not saved.</p>
    </section>
  </div>
</main>
<script>
const RINGS = __RINGS_JSON__;
const $ = id => document.getElementById(id), NS = 'http://www.w3.org/2000/svg', choice = {};
let current = 0;
function el(tag, attrs, parent) { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); parent.appendChild(n); return n; }
function drawList() {
  $('list').replaceChildren(...RINGS.map((r, i) => {
    const b = document.createElement('button'), top = document.createElement('b'), a = document.createElement('span'), m = document.createElement('span'), s = document.createElement('small');
    a.textContent = r.size + ' applications'; m.textContent = r.money; s.textContent = r.id + ' · ' + (choice[r.id] || r.level + ' risk');
    top.append(a, m); b.append(top, s); b.setAttribute('aria-current', i === current); b.onclick = () => { current = i; draw(); }; return b;
  }));
}
function draw() {
  drawList(); const r = RINGS[current]; if (!r) { $('headline').textContent = 'No suspicious groups found.'; return; }
  $('tag').textContent = choice[r.id] || r.level + ' risk'; $('tag').className = 'tag ' + (choice[r.id] ? 'done' : r.level);
  $('headline').textContent = r.headline; $('size').textContent = r.size + ' applications'; $('money').textContent = r.money; $('span').textContent = r.span; $('check').textContent = r.check;
  $('reasons').replaceChildren(...r.reasons.map(t => { const li = document.createElement('li'); li.textContent = t; return li; }));
  $('detail').textContent = 'Select any dot or square for details.';
  const g = $('graph'); g.replaceChildren(); const at = Object.fromEntries(r.nodes.map(n => [n.id, n]));
  r.edges.forEach(e => el('line', { x1: at[e.source].x, y1: at[e.source].y, x2: at[e.target].x, y2: at[e.target].y, stroke: `var(--${e.type})`, 'stroke-width': 1.6, 'stroke-opacity': .55 }, g));
  r.nodes.forEach(n => {
    const k = el('g', { tabindex: 0, role: 'button', 'aria-label': n.detail }, g), s = Math.min(26, 11 + n.size * 1.2);
    if (n.type === 'app') el('circle', { cx: n.x, cy: n.y, r: 6, fill: 'var(--app)', stroke: '#fff', 'stroke-width': 1.5 }, k);
    else el('rect', { x: n.x - s / 2, y: n.y - s / 2, width: s, height: s, rx: 4, fill: `var(--${n.type})`, stroke: '#fff', 'stroke-width': 1.5 }, k);
    k.onclick = k.onfocus = () => { $('detail').textContent = n.detail; };
  });
  r.nodes.filter(n => n.label).forEach(n => { const t = el('text', { x: Math.max(75, Math.min(625, n.x)), y: Math.min(404, n.y + 30), 'text-anchor': 'middle' }, g); t.textContent = n.label; });
  const tl = $('time'); tl.replaceChildren(); const ms = r.times.map(t => +new Date(t)), lo = ms[0], width = Math.max(1, ms[ms.length - 1] - lo), bins = {};
  el('line', { x1: 8, x2: 312, y1: 54, y2: 54, stroke: 'var(--line)' }, tl);
  ms.forEach(t => { const b = Math.round((t - lo) / width * 38); bins[b] = (bins[b] || 0) + 1; }); const tall = Math.max(...Object.values(bins));
  Object.entries(bins).forEach(([b, n]) => el('rect', { x: 8 + b * 7.8, y: 54 - 44 * n / tall, width: 6, height: 44 * n / tall, rx: 1, fill: 'var(--bad)' }, tl));
  const fmt = t => new Date(t).toLocaleString('en-IN', { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' });
  [[8, 'start', ms[0]], [312, 'end', ms[ms.length - 1]]].forEach(([x, a, t]) => { const n = el('text', { x, y: 70, 'text-anchor': a, style: 'font-size:11px;font-weight:400' }, tl); n.textContent = fmt(t); });
}
$('count').textContent = RINGS.length;
$('hold').onclick = () => { choice[RINGS[current].id] = 'Held'; draw(); }; $('clear').onclick = () => { choice[RINGS[current].id] = 'Marked honest'; draw(); };
if (location.hash) current = Math.max(0, RINGS.findIndex(r => r.id === location.hash.slice(1)));
draw();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="testcases/applications.csv")
    ap.add_argument("--output", default="ring_view.html")
    args = ap.parse_args()
    with open(args.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    scores, _, _, _, explanations = extract_v4_features_and_rings(rows)
    payloads = build_ring_payloads(rows, scores, explanations)
    # "<" is escaped so that a name in the data can never end the script block
    data = json.dumps(payloads, ensure_ascii=False).replace("<", "\\u003c")
    Path(args.output).write_text(HTML_TEMPLATE.replace("__RINGS_JSON__", data), encoding="utf-8", newline="\n")
    print(f"Wrote {args.output} with {len(payloads)} groups.")
    for p in payloads:
        print(f"  {p['id']} {p['size']:3d} {p['level']:6s} {p['headline']} | {' '.join(p['reasons'])}")


if __name__ == "__main__":
    main()
