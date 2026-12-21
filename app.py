"""
app.py — Zero-Dependency Interactive Demo Console for RuleGuard KG (Loop A + Loop B).

Uses Python's built-in http.server so it launches immediately with `py app.py`
on http://127.0.0.1:8000 with zero external installs required.
"""

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from kg_engine import StableBetaGraphGate, TwoStageClauseRetriever
from mcp_rules import adjudicate_claim, run_sdlc_regulatory_regression
from policy_data import TEST_CLAIMS


# Initialize shared engines once at startup
RETRIEVER = TwoStageClauseRetriever(use_hf_models=False)
BETA_GATE = StableBetaGraphGate(dim=8, tau=0.5, seed=42)
CLAIMS_BY_ID = {c.claim_id: c for c in TEST_CLAIMS}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RuleGuard KG — Closed-Loop P&C Insurance AI Console</title>
<style>
  :root {
    --bg: #0b0f1e;
    --panel: #131a31;
    --panel-alt: #192240;
    --border: #26335c;
    --text: #eef2ff;
    --muted: #9aa7cc;
    --blue: #4f6ef7;
    --green: #34d399;
    --amber: #f59e0b;
    --red: #f87171;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    padding: 24px;
  }
  .container { max-width: 1220px; margin: 0 auto; }
  header {
    display: flex; justify-content: space-between; align-items: center;
    border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px;
    flex-wrap: wrap; gap: 12px;
  }
  h1 { font-size: 24px; font-weight: 700; letter-spacing: -0.3px; }
  h1 span { color: var(--green); }
  .subtitle { color: var(--muted); font-size: 13px; margin-top: 2px; }
  .tabs { display: flex; gap: 10px; }
  .tab-btn {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 10px 18px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px;
  }
  .tab-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); }
  .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }
  .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .kpi-val { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; margin-bottom: 18px;
  }
  .card-title { font-size: 15px; font-weight: 700; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700;
  }
  .b-green { background: rgba(52,211,153,0.16); color: var(--green); }
  .b-amber { background: rgba(245,158,11,0.18); color: var(--amber); }
  .b-red { background: rgba(248,113,113,0.18); color: var(--red); }
  .b-blue { background: rgba(79,110,247,0.2); color: #93c5fd; }
  .btn-action {
    background: var(--amber); color: #111; border: none; padding: 7px 14px;
    border-radius: 6px; font-weight: 700; font-size: 12px; cursor: pointer;
  }
  .btn-action.done { background: var(--green); color: #0b0f1e; }
  .grid-2 { display: grid; grid-template-columns: 340px 1fr; gap: 18px; }
  .claim-item {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; margin-bottom: 10px; cursor: pointer; transition: border-color 0.15s;
  }
  .claim-item:hover, .claim-item.active { border-color: var(--blue); background: #1e2a50; }
  .claim-id { font-weight: 700; font-size: 14px; display: flex; justify-content: space-between; }
  .claim-meta { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; }
  .step-box {
    background: var(--panel-alt); border-left: 3px solid var(--blue);
    padding: 9px 12px; border-radius: 6px; margin-bottom: 8px; font-size: 13px;
  }
  .step-box.warn { border-left-color: var(--amber); }
  .step-box.pass { border-left-color: var(--green); }
  .quote {
    background: #0d1326; border: 1px solid var(--border); padding: 10px 12px;
    border-radius: 8px; font-size: 12px; color: #cbd5e1; margin-top: 6px;
  }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>RuleGuard <span>KG</span> — Closed-Loop P&amp;C Insurance AI</h1>
      <div class="subtitle">Stable-Beta Build-Time &mu;-Gate &bull; TimelyRAG Temporal Versioning &bull; Two-Stage Cross-Encoder &bull; Deterministic MCP Execution</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" id="btn-loop-a" onclick="switchTab('a')">Loop A: AI SDLC &amp; &mu;-Gate</button>
      <button class="tab-btn" id="btn-loop-b" onclick="switchTab('b')">Loop B: Live Claims Guardrail</button>
    </div>
  </header>

  <!-- TAB 1: LOOP A -->
  <section id="tab-a">
    <div class="kpi-row" id="loop-a-kpis"></div>

    <div class="card">
      <div class="card-title">
        <span>1. Stable-Beta Build-Time Graph Quality Gate (&tau; = 0.50)</span>
        <button class="btn-action" id="ba-signoff-btn" onclick="toggleSignoff()">BA Sign-Off: Resolve Semantic Conflict</button>
      </div>
      <div id="kg-audit-body"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>2. Deterministic MCP Regression Diff (TX-DOI-2026-07: v1 &rarr; v2)</span>
        <span class="badge b-blue">Effective 2026-07-01</span>
      </div>
      <div id="regression-table"></div>
    </div>
  </section>

  <!-- TAB 2: LOOP B -->
  <section id="tab-b" class="hidden">
    <div class="grid-2">
      <div>
        <div class="card-title">P&amp;C Edge-Case Claims (Click to Adjudicate)</div>
        <div id="claims-list"></div>
      </div>
      <div id="claim-detail"></div>
    </div>
  </section>
</div>

<script>
let sdlcData = null;
let baSignedOff = false;
let claimsList = [];

function switchTab(t) {
  document.getElementById('tab-a').classList.toggle('hidden', t !== 'a');
  document.getElementById('tab-b').classList.toggle('hidden', t !== 'b');
  document.getElementById('btn-loop-a').classList.toggle('active', t === 'a');
  document.getElementById('btn-loop-b').classList.toggle('active', t === 'b');
}

function fmtUsd(v) {
  return '$' + Number(v).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function toggleSignoff() {
  baSignedOff = !baSignedOff;
  const btn = document.getElementById('ba-signoff-btn');
  btn.textContent = baSignedOff ? 'BA Sign-Off Cleared (Click to Reset)' : 'BA Sign-Off: Resolve Semantic Conflict';
  btn.classList.toggle('done', baSignedOff);
  renderLoopA();
}

function renderLoopA() {
  if (!sdlcData) return;
  const kg = sdlcData.kg_gate_summary;
  const gateStatus = baSignedOff ? 'READY_TO_DEPLOY_V2' : sdlcData.release_gate_status;
  const gateColor = baSignedOff ? 'var(--green)' : 'var(--amber)';

  document.getElementById('loop-a-kpis').innerHTML = `
    <div class="kpi"><div class="kpi-label">Release Gate</div><div class="kpi-val" style="font-size:15px;color:${gateColor}">${gateStatus}</div></div>
    <div class="kpi"><div class="kpi-label">Stable-Beta &Delta;&mu; Diagnostic</div><div class="kpi-val" style="color:var(--green)">${kg.delta_mu}</div><div class="subtitle">&mu;_clean ${kg.mu_clean_mean} vs &mu;_noisy ${kg.mu_noisy_mean}</div></div>
    <div class="kpi"><div class="kpi-label">Legacy Noise Pruned</div><div class="kpi-val" style="color:var(--red)">${kg.pruned_count} / ${kg.total_triples}</div><div class="subtitle">${kg.retained_count} clean triples retained</div></div>
    <div class="kpi"><div class="kpi-label">Unintended Regressions</div><div class="kpi-val" style="color:var(--green)">${sdlcData.unintended_regressions}</div><div class="subtitle">Zero drift on non-target perils</div></div>
  `;

  let rows = '';
  kg.pruned_triples.forEach(p => {
    rows += `<tr><td class="mono">${p.triple}</td><td>${p.mu}</td><td><span class="badge b-red">PRUNED (${p.noise_type})</span></td><td>Blocked at build time (&mu; &lt; 0.50)</td></tr>`;
  });
  kg.flagged_conflicts.forEach(f => {
    const badge = baSignedOff ? '<span class="badge b-green">RESOLVED BY BA</span>' : '<span class="badge b-amber">FLAGGED CONFLICT</span>';
    rows += `<tr><td class="mono">${f.triple}</td><td>${f.mu}</td><td>${badge}</td><td>${f.reason}</td></tr>`;
  });

  document.getElementById('kg-audit-body').innerHTML = `
    <table>
      <thead><tr><th>Candidate KG Triple</th><th>Beta &mu;</th><th>Gate Action</th><th>Engineering Explanation</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;

  let regRows = '';
  sdlcData.regression_diffs.forEach(d => {
    const deltaStr = (d.delta_usd >= 0 ? '+' : '') + fmtUsd(d.delta_usd);
    const liveBadge = d.live_routed_version === 'v1' ? '<span class="badge b-blue">v1 Locked</span>' : '<span class="badge b-green">v2 Active</span>';
    regRows += `
      <tr>
        <td class="mono">${d.claim_id}</td>
        <td>${d.date_of_loss}</td>
        <td>${d.peril}</td>
        <td>${fmtUsd(d.v1_payout_usd)}</td>
        <td>${fmtUsd(d.v2_payout_usd)}</td>
        <td style="color:${d.delta_usd > 0 ? 'var(--amber)' : 'var(--muted)'};font-weight:700">${deltaStr}</td>
        <td>${liveBadge} (${fmtUsd(d.live_payout_usd)})</td>
        <td><span class="badge b-green">PASS</span></td>
      </tr>
    `;
  });

  document.getElementById('regression-table').innerHTML = `
    <div class="subtitle" style="margin-bottom:10px">${sdlcData.patch_summary}</div>
    <table>
      <thead><tr><th>Claim</th><th>Date of Loss</th><th>Peril</th><th>v1 Payout</th><th>v2 Payout</th><th>Delta</th><th>Live Temporal Route</th><th>Status</th></tr></thead>
      <tbody>${regRows}</tbody>
    </table>
  `;
}

async function selectClaim(claimId) {
  document.querySelectorAll('.claim-item').forEach(el => {
    el.classList.toggle('active', el.dataset.id === claimId);
  });
  const res = await fetch('/api/claims/adjudicate?claim_id=' + encodeURIComponent(claimId));
  const d = await res.json();

  const isEsc = d.decision.includes('ESCALATE');
  const decBadge = isEsc ? 'b-amber' : 'b-green';
  const traceHtml = d.audit_trace.map(s => {
    const cls = s.status === 'WARN' || s.status === 'ESCALATE' ? 'warn' : 'pass';
    return `<div class="step-box ${cls}"><strong>${s.step}</strong> <span class="badge ${cls === 'warn' ? 'b-amber' : 'b-green'}">${s.status}</span><div>${s.detail}</div></div>`;
  }).join('');

  const formulaHtml = d.payout.formula_steps.map(f => `<div class="mono">&bull; ${f}</div>`).join('');
  const clausesHtml = d.retrieval.results.map(r => {
    const lift = r.rank_lift > 0 ? `<span class="badge b-green">Lifted #${r.bi_encoder_rank} &rarr; #${r.cross_encoder_rank}</span>` : `<span class="badge b-blue">Rank #${r.cross_encoder_rank}</span>`;
    return `
      <div style="margin-bottom:12px">
        <div><strong>${r.form_id}</strong> &mdash; ${r.title} ${lift} <span class="subtitle">(cross=${r.cross_score})</span></div>
        <div class="quote">${r.quoted_text}</div>
      </div>
    `;
  }).join('');

  document.getElementById('claim-detail').innerHTML = `
    <div class="card">
      <div class="card-title">
        <span>${d.claim_id} &mdash; ${d.insured_name} (${d.policy_id})</span>
        <span class="badge ${decBadge}">${d.decision}</span>
      </div>
      <div style="margin-bottom:10px;font-size:13px">${d.decision_reason}</div>
      <div class="kpi-row" style="grid-template-columns:repeat(3,1fr);margin-bottom:12px">
        <div class="kpi"><div class="kpi-label">Governing Rule</div><div class="kpi-val" style="font-size:18px">${d.governing_version.toUpperCase()}</div><div class="subtitle">Loss: ${d.date_of_loss}</div></div>
        <div class="kpi"><div class="kpi-label">MCP Payout</div><div class="kpi-val" style="font-size:18px;color:${isEsc ? 'var(--amber)' : 'var(--green)'}">${fmtUsd(d.payout.payout_usd)}</div><div class="subtitle">Normalized Loss: ${fmtUsd(d.normalized_loss_usd)}</div></div>
        <div class="kpi"><div class="kpi-label">NAIC Model 902</div><div class="kpi-val" style="font-size:18px;color:var(--green)">${d.naic_902_validation.passed ? 'VERIFIED' : 'FAILED'}</div><div class="subtitle">${d.naic_902_validation.cited_forms.join(', ')}</div></div>
      </div>
      ${d.unit_warning ? `<div class="step-box warn"><strong>Unit-Semantics Guardrail:</strong> ${d.unit_warning}</div>` : ''}
      <div class="subtitle" style="margin:10px 0 6px"><strong>Deterministic MCP Calculation Trace:</strong></div>
      <div class="quote" style="margin-bottom:14px">${formulaHtml}</div>
      <div class="subtitle" style="margin-bottom:6px"><strong>Durable Execution Audit Trail:</strong></div>
      ${traceHtml}
    </div>
    <div class="card">
      <div class="card-title">
        <span>Two-Stage Retrieval (Bi-Encoder &rarr; Cross-Encoder)</span>
        <span class="badge b-blue">${d.precedence_chain.join(' | ') || 'Base Form Only'}</span>
      </div>
      ${clausesHtml}
    </div>
  `;
}

async function init() {
  const [rA, rC] = await Promise.all([
    fetch('/api/sdlc/regression'),
    fetch('/api/claims/list')
  ]);
  sdlcData = await rA.json();
  claimsList = await rC.json();
  renderLoopA();

  const tags = {
    'CLM-2026-001': 'Temporal Version Drift (v1 Loss, v2 Report)',
    'CLM-2026-002': 'Post-Circular v2 Sub-Limit ($10k)',
    'CLM-2026-003': 'Legal Opposite (Surface Flood) + NAIC 902',
    'CLM-2026-004': 'Unit Scaling ($ Thousands) + 2% Wind Ded',
    'CLM-2026-005': 'Out-of-Sequence Backdate + Missing Report'
  };
  document.getElementById('claims-list').innerHTML = claimsList.map(c => `
    <div class="claim-item" data-id="${c.claim_id}" onclick="selectClaim('${c.claim_id}')">
      <div class="claim-id"><span>${c.claim_id}</span><span class="badge b-blue">${c.date_of_loss}</span></div>
      <div class="claim-meta">${c.insured_name} &bull; ${tags[c.claim_id] || c.peril_category}</div>
    </div>
  `).join('');

  if (claimsList.length > 0) selectClaim(claimsList[0].claim_id);
}

init();
</script>
</body>
</html>
"""


class RuleGuardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: object, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/sdlc/regression":
            self._send_json(run_sdlc_regulatory_regression(TEST_CLAIMS, RETRIEVER, BETA_GATE))
            return

        if parsed.path == "/api/claims/list":
            summary = [
                {
                    "claim_id": c.claim_id,
                    "insured_name": c.insured_name,
                    "date_of_loss": c.date_of_loss,
                    "peril_category": c.peril_category,
                }
                for c in TEST_CLAIMS
            ]
            self._send_json(summary)
            return

        if parsed.path == "/api/claims/adjudicate":
            qs = parse_qs(parsed.query)
            cid = qs.get("claim_id", ["CLM-2026-001"])[0]
            claim = CLAIMS_BY_ID.get(cid)
            if not claim:
                self._send_json({"error": f"Unknown claim_id: {cid}"}, status=404)
                return
            self._send_json(adjudicate_claim(claim, RETRIEVER))
            return

        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args) -> None:
        return


def run_server(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    server = HTTPServer((host, port), RuleGuardHandler)
    url = f"http://{host}:{port}"
    print(f"RuleGuard KG Console running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped cleanly.")
        server.server_close()


if __name__ == "__main__":
    run_server()