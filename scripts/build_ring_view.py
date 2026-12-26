#!/usr/bin/env python3
"""Build a standalone, zero-dependency HTML Analyst 'Ring View' (ring_view.html).

Reads applications.csv and runs the V4 detector to generate a single-screen interactive
triage dashboard designed to be understood by a non-expert in under 30 seconds.

Usage:
    python scripts/build_ring_view.py --input testcases/applications.csv --output ring_view.html
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import extract_v4_features_and_rings


def build_ring_payloads(rows, scores, ring_ids, explanations):
    payloads = []
    for exp in sorted(explanations, key=lambda x: (-x["risk_score"], -x["size"])):
        rid = exp["ring_id"]
        idxs = exp["member_indices"]
        sub_rows = [rows[i] for i in idxs]

        # Collect shared entities (degree >= 2 inside this ring)
        from collections import Counter
        dev_c = Counter(r["device_id"] for r in sub_rows)
        sim_c = Counter(r["sim_hash"] for r in sub_rows)
        pay_c = Counter(r["payout_account_hash"] for r in sub_rows)

        nodes = []
        edges = []
        ent_node_ids = {}

        def add_ent(kind, raw_val, deg):
            key = f"{kind}:{raw_val}"
            if key not in ent_node_ids:
                nid = f"E_{len(ent_node_ids)}"
                ent_node_ids[key] = nid
                nodes.append({
                    "id": nid,
                    "label": f"{kind.upper()} ({deg}x)",
                    "detail": f"{kind}: {raw_val[:12]}... (shared by {deg} apps)",
                    "type": kind,
                })
            return ent_node_ids[key]

        for i in idxs:
            r = rows[i]
            aid = r["application_id"]
            nodes.append({
                "id": aid,
                "label": aid,
                "detail": f"{aid} | {r['name']} | Rs.{r['amount']} | {r['ts']} | PIN {r['pin_code']}",
                "type": "app",
                "score": round(float(scores[i]), 3),
                "ts": r["ts"],
                "amount": int(float(r["amount"])),
                "name": r["name"],
                "pin": r["pin_code"],
            })
            if pay_c[r["payout_account_hash"]] >= 2:
                en = add_ent("payout", r["payout_account_hash"], pay_c[r["payout_account_hash"]])
                edges.append({"source": aid, "target": en, "type": "payout"})
            if sim_c[r["sim_hash"]] >= 2:
                en = add_ent("sim", r["sim_hash"], sim_c[r["sim_hash"]])
                edges.append({"source": aid, "target": en, "type": "sim"})
            if dev_c[r["device_id"]] >= 2:
                en = add_ent("device", r["device_id"], dev_c[r["device_id"]])
                edges.append({"source": aid, "target": en, "type": "device"})

        # Build plain-English 1-sentence verdict
        u_pay = len(pay_c)
        u_dev = len(dev_c)
        u_sim = len(sim_c)
        span_txt = f"{exp['span_days'] * 24:.1f} hours" if exp["span_days"] < 1.5 else f"{exp['span_days']:.1f} days"
        verdict = (
            f"{exp['size']} applications requesting Rs.{exp['exposure_inr']:,} over {span_txt} "
            f"using {u_dev} device(s), {u_sim} SIM(s), and {u_pay} payout account(s)."
        )
        timeline = sorted([{"ts": r["ts"], "aid": r["application_id"], "amt": int(float(r["amount"]))} for r in sub_rows], key=lambda x: x["ts"])

        payloads.append({
            "ring_id": rid,
            "size": exp["size"],
            "risk_score": exp["risk_score"],
            "exposure_inr": exp["exposure_inr"],
            "span_txt": span_txt,
            "verdict": verdict,
            "reasons": exp["reasons"] or ["Coordinated multi-entity overlap detected."],
            "nodes": nodes,
            "edges": edges,
            "timeline": timeline,
        })
    return payloads


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PS-02 Analyst Ring View</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --red:#ef4444; --amber:#f59e0b; --blue:#38bdf8; --green:#22c55e; }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); display:flex; height:100vh; overflow:hidden; }
  aside { width:240px; background:#0b1120; border-right:1px solid var(--border); overflow-y:auto; padding:14px; }
  aside h2 { font-size:14px; text-transform:uppercase; letter-spacing:0.08em; color:var(--muted); margin:0 0 10px; }
  .ring-btn { width:100%; text-align:left; background:var(--panel); border:1px solid var(--border); color:var(--text); padding:10px; border-radius:8px; margin-bottom:8px; cursor:pointer; }
  .ring-btn.active { border-color:var(--red); background:#291a24; }
  .ring-btn .top { display:flex; justify-content:space-between; font-weight:600; font-size:13px; }
  .ring-btn .sub { font-size:11px; color:var(--muted); margin-top:4px; }
  main { flex:1; display:flex; flex-direction:column; padding:16px 20px; overflow-y:auto; gap:14px; }
  .header { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; }
  .badge { background:var(--red); color:#fff; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:700; }
  .kpis { display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; }
  .kpi { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; }
  .kpi .lbl { font-size:11px; color:var(--muted); text-transform:uppercase; }
  .kpi .val { font-size:20px; font-weight:700; margin-top:4px; }
  .verdict { background:#172554; border:1px solid #1d4ed8; border-radius:10px; padding:12px 14px; font-size:14px; line-height:1.45; }
  .workspace { display:grid; grid-template-columns:2fr 1fr; gap:14px; flex:1; min-height:380px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; display:flex; flex-direction:column; }
  .card h3 { margin:0 0 8px; font-size:13px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }
  svg { width:100%; height:100%; min-height:330px; background:#0b1120; border-radius:8px; }
  .legend { display:flex; gap:14px; font-size:12px; color:var(--muted); margin-top:8px; flex-wrap:wrap; }
  .dot { display:inline-block; width:10px; height:10px; margin-right:5px; vertical-align:middle; }
  ul.reasons { margin:4px 0 12px; padding-left:18px; font-size:13px; line-height:1.55; }
  .timeline { background:#0b1120; border-radius:8px; padding:10px; height:90px; position:relative; margin-top:6px; }
  .inspector { font-size:12px; color:#cbd5e1; background:#0b1120; padding:10px; border-radius:8px; margin-top:auto; min-height:46px; }
  .actions { display:flex; gap:8px; margin-top:10px; }
  .btn-hold { flex:1; background:var(--red); color:#fff; border:none; padding:9px; border-radius:8px; font-weight:600; cursor:pointer; }
  .btn-ok { flex:1; background:#334155; color:#fff; border:none; padding:9px; border-radius:8px; font-weight:600; cursor:pointer; }
</style>
</head>
<body>
<aside>
  <h2>Flagged Rings (<span id="ring-count">0</span>)</h2>
  <div id="ring-list"></div>
</aside>
<main>
  <div class="header">
    <div>
      <strong id="ring-title" style="font-size:20px;">Ring Triage</strong>
      <span id="risk-badge" class="badge" style="margin-left:10px;">HOLD DISBURSAL</span>
    </div>
    <div style="font-size:12px;color:var(--muted);">PS-02 Analyst Ring View &middot; Read in 30 seconds</div>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Applications</div><div class="val" id="k-size">-</div></div>
    <div class="kpi"><div class="lbl">Exposure Blocked</div><div class="val" id="k-exp">-</div></div>
    <div class="kpi"><div class="lbl">Risk Score</div><div class="val" id="k-risk">-</div></div>
    <div class="kpi"><div class="lbl">Activity Span</div><div class="val" id="k-span">-</div></div>
  </div>
  <div class="verdict" id="verdict-box"></div>
  <div class="workspace">
    <div class="card">
      <h3>Shared-Entity Skeleton Graph (click any node to inspect)</h3>
      <svg id="graph-svg" viewBox="0 0 680 380"></svg>
      <div class="legend">
        <span><span class="dot" style="background:#ef4444;transform:rotate(45deg);"></span>Shared Payout Account</span>
        <span><span class="dot" style="background:#38bdf8;"></span>Shared SIM</span>
        <span><span class="dot" style="background:#f59e0b;"></span>Shared Device</span>
        <span><span class="dot" style="background:#94a3b8;border-radius:50%;"></span>Loan Application</span>
      </div>
    </div>
    <div class="card">
      <h3>Top 3 Plain-Language Reasons</h3>
      <ul class="reasons" id="reason-list"></ul>
      <h3>Application Burst Timeline</h3>
      <div class="timeline" id="timeline-box"></div>
      <div class="inspector" id="inspector">Click any node in the graph to inspect application or shared-entity details.</div>
      <div class="actions">
        <button class="btn-hold" onclick="alert('Disbursal HELD for ' + currentRing.ring_id)">Hold Disbursal</button>
        <button class="btn-ok" onclick="alert('Marked ' + currentRing.ring_id + ' for manual review')">Mark Benign</button>
      </div>
    </div>
  </div>
</main>
<script>
const RINGS = __RINGS_JSON__;
let currentRing = RINGS[0] || null;
document.getElementById('ring-count').textContent = RINGS.length;

function renderList() {
  const el = document.getElementById('ring-list');
  el.innerHTML = '';
  RINGS.forEach((r, idx) => {
    const b = document.createElement('button');
    b.className = 'ring-btn' + (currentRing && currentRing.ring_id === r.ring_id ? ' active' : '');
    b.innerHTML = `<div class="top"><span>${r.ring_id}</span><span style="color:#f87171">${r.risk_score.toFixed(2)}</span></div>
                   <div class="sub">${r.size} apps &middot; Rs.${r.exposure_inr.toLocaleString('en-IN')}</div>`;
    b.onclick = () => { currentRing = r; renderList(); renderRing(r); };
    el.appendChild(b);
  });
}

function renderRing(r) {
  if (!r) return;
  document.getElementById('ring-title').textContent = r.ring_id;
  document.getElementById('risk-badge').textContent = r.risk_score >= 0.55 ? 'HIGH RISK · HOLD DISBURSAL' : 'REVIEW CLUSTER';
  document.getElementById('k-size').textContent = r.size;
  document.getElementById('k-exp').textContent = 'Rs.' + r.exposure_inr.toLocaleString('en-IN');
  document.getElementById('k-risk').textContent = r.risk_score.toFixed(3);
  document.getElementById('k-span').textContent = r.span_txt;
  document.getElementById('verdict-box').textContent = r.verdict;
  document.getElementById('reason-list').innerHTML = r.reasons.map(x => `<li>${x}</li>`).join('');
  document.getElementById('inspector').textContent = 'Click any node in the graph to inspect details.';

  // Deterministic concentric layout: shared entities in inner ring, applications in outer ring
  const svg = document.getElementById('graph-svg');
  svg.innerHTML = '';
  const cx = 340, cy = 190;
  const ents = r.nodes.filter(n => n.type !== 'app');
  const apps = r.nodes.filter(n => n.type === 'app');
  const pos = {};
  ents.forEach((n, i) => {
    const ang = (2 * Math.PI * i) / Math.max(1, ents.length);
    const rad = ents.length === 1 ? 0 : 72;
    pos[n.id] = { x: cx + rad * Math.cos(ang), y: cy + rad * Math.sin(ang) };
  });
  apps.forEach((n, i) => {
    const ang = (2 * Math.PI * i) / Math.max(1, apps.length);
    const rad = 155;
    pos[n.id] = { x: cx + rad * Math.cos(ang), y: cy + rad * Math.sin(ang) };
  });

  const edgeColors = { payout: '#ef4444', sim: '#38bdf8', device: '#f59e0b' };
  r.edges.forEach(e => {
    const p1 = pos[e.source], p2 = pos[e.target];
    if (!p1 || !p2) return;
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', p1.x); line.setAttribute('y1', p1.y);
    line.setAttribute('x2', p2.x); line.setAttribute('y2', p2.y);
    line.setAttribute('stroke', edgeColors[e.type] || '#64748b');
    line.setAttribute('stroke-opacity', '0.55');
    line.setAttribute('stroke-width', e.type === 'payout' ? '2.2' : '1.4');
    svg.appendChild(line);
  });

  r.nodes.forEach(n => {
    const p = pos[n.id];
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.style.cursor = 'pointer';
    g.onclick = () => { document.getElementById('inspector').textContent = n.detail; };
    if (n.type === 'payout') {
      const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
      poly.setAttribute('points', `${p.x},${p.y-11} ${p.x+11},${p.y} ${p.x},${p.y+11} ${p.x-11},${p.y}`);
      poly.setAttribute('fill', '#ef4444'); poly.setAttribute('stroke', '#fff'); poly.setAttribute('stroke-width', '1.5');
      g.appendChild(poly);
    } else if (n.type === 'sim') {
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('x', p.x - 8); rect.setAttribute('y', p.y - 8); rect.setAttribute('width', 16); rect.setAttribute('height', 16);
      rect.setAttribute('fill', '#38bdf8'); rect.setAttribute('stroke', '#fff');
      g.appendChild(rect);
    } else if (n.type === 'device') {
      const tri = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
      tri.setAttribute('points', `${p.x},${p.y-10} ${p.x+10},${p.y+8} ${p.x-10},${p.y+8}`);
      tri.setAttribute('fill', '#f59e0b'); tri.setAttribute('stroke', '#fff');
      g.appendChild(tri);
    } else {
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      c.setAttribute('cx', p.x); c.setAttribute('cy', p.y); c.setAttribute('r', '6');
      c.setAttribute('fill', '#94a3b8'); c.setAttribute('stroke', '#0f172a');
      g.appendChild(c);
    }
    if (n.type !== 'app') {
      const txt = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      txt.setAttribute('x', p.x); txt.setAttribute('y', p.y + 22);
      txt.setAttribute('text-anchor', 'middle'); txt.setAttribute('fill', '#e2e8f0'); txt.setAttribute('font-size', '10');
      txt.textContent = n.label;
      g.appendChild(txt);
    }
    svg.appendChild(g);
  });

  // Render timeline strip
  const tl = document.getElementById('timeline-box');
  tl.innerHTML = '';
  const times = r.timeline.map(x => new Date(x.ts).getTime());
  const tMin = Math.min(...times), tMax = Math.max(...times);
  const span = Math.max(1, tMax - tMin);
  r.timeline.forEach((item, i) => {
    const pct = 4 + 92 * ((times[i] - tMin) / span);
    const dot = document.createElement('div');
    dot.title = `${item.aid} | ${item.ts} | Rs.${item.amt}`;
    dot.style.cssText = `position:absolute;left:${pct}%;top:${22 + (i % 4) * 14}px;width:8px;height:8px;border-radius:50%;background:#f87171;`;
    tl.appendChild(dot);
  });
  const axis = document.createElement('div');
  axis.style.cssText = 'position:absolute;bottom:4px;left:8px;right:8px;display:flex;justify-content:space-between;font-size:10px;color:#94a3b8;';
  axis.innerHTML = `<span>${r.timeline[0].ts.slice(0,16)}</span><span>${r.timeline[r.timeline.length-1].ts.slice(0,16)}</span>`;
  tl.appendChild(axis);
}

renderList();
if (currentRing) renderRing(currentRing);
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

    scores, ring_ids, _, _, explanations = extract_v4_features_and_rings(rows)
    payloads = build_ring_payloads(rows, scores, ring_ids, explanations)
    html = HTML_TEMPLATE.replace("__RINGS_JSON__", json.dumps(payloads))
    Path(args.output).write_text(html, encoding="utf-8")
    print(f"Wrote {args.output} with {len(payloads)} interactive rings.")


if __name__ == "__main__":
    main()
