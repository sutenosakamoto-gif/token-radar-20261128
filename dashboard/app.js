// Token Launch Radar — the dashboard page. No framework, no network: it
// renders window.RADAR, the data.js the program wrote beside board.json, and
// it re-derives every expected value from the published fitted value and odds
// before it shows the board, so what a reader sees is checked against the
// model on the page itself.
'use strict';

const R = window.RADAR;
const main = document.getElementById('board');

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const money = (n) => (n === null || n === undefined ? '—' : '$' + Math.round(n).toLocaleString('en-US'));
const moneyShort = (n) => (n === null || n === undefined ? '—' : Math.abs(n) >= 1_000_000 ? '$' + (n / 1_000_000).toFixed(2) + 'M' : money(n));
const money2 = (n) => (n === null || n === undefined ? '—' : '$' + Number(n).toFixed(2));
const pct = (n) => (n === null || n === undefined ? '—' : (n > 0 ? '+' : '') + n.toFixed(1) + '%');
const ageText = (d) => (d === null || d === undefined ? 'unknown' : d >= 730 ? (d / 365).toFixed(1) + ' y' : d + ' d');
const cls7d = (n) => (n === null || n === undefined ? '' : n > 0 ? 'up' : n < 0 ? 'down' : '');

/** The same FNV-1a fingerprint lib/model.ts prints: recomputed here over the rows as rendered. */
function checksum(rows) {
  let h = 0x811c9dc5;
  const text = rows.map((r) => `${r.slug}:${r.implied_value_usd}`).join('|');
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}
let agree = 0;
for (const r of R.rows) if (Math.round(r.value_at_launch_usd * r.launch_odds) === r.implied_value_usd) agree++;
const sumOk = checksum(R.rows) === R.board_checksum;

// ------------------------------------------------------------------ hash state
function readHash() {
  const out = { q: '', category: '', set: 'all', sort: 'rank', p: '' };
  const h = location.hash.replace(/^#/, '');
  for (const part of h.split('&')) {
    const eq = part.indexOf('=');
    if (eq < 0) continue;
    const k = part.slice(0, eq);
    const v = decodeURIComponent(part.slice(eq + 1));
    if (k in out) out[k] = v;
  }
  return out;
}
function writeHash(state) {
  const parts = [];
  for (const k of ['q', 'category', 'set', 'sort', 'p']) {
    if (state[k] && state[k] !== 'all' && !(k === 'sort' && state[k] === 'rank')) parts.push(`${k}=${encodeURIComponent(state[k])}`);
    if (k === 'set' && state.set && state.set !== 'all') { /* set already handled above */ }
  }
  const h = parts.join('&');
  if (`#${h}` !== location.hash) history.replaceState(null, '', h ? `#${h}` : location.pathname + location.search);
  render();
}

// ------------------------------------------------------------------ board table
function visibleRows(state) {
  let rows = R.rows.filter((r) => {
    if (state.category && r.category !== state.category) return false;
    if (state.set === 'watchlist' && r.tvl_usd < R.floor_usd) return false;
    if (state.set === 'early' && r.tvl_usd >= R.floor_usd) return false;
    if (state.q) {
      const q = state.q.toLowerCase();
      if (!r.name.toLowerCase().includes(q) && !r.slug.toLowerCase().includes(q)) return false;
    }
    return true;
  });
  const key = {
    rank: (r) => r.rank,
    ev: (r) => -r.implied_value_usd,
    tvl: (r) => -r.tvl_usd,
    change: (r) => -(r.change_7d ?? -Infinity),
    age: (r) => -(r.age_days ?? -1),
    odds: (r) => -r.launch_odds,
    net: (r) => -r.net_per_hour_usd,
  }[state.sort] || ((r) => r.rank);
  rows = [...rows].sort((a, b) => key(a) - key(b) || a.rank - b.rank);
  return rows;
}

function boardTable(state) {
  const rows = visibleRows(state);
  const head = `<tr><th>#</th><th class="l">Protocol</th><th class="l">Category</th><th>TVL</th><th>7d</th><th>Age</th><th>Odds</th><th>Value at launch</th><th>Expected value</th><th class="l">P25–P75 range</th><th class="l">Verdict</th><th>Net $/h</th></tr>`;
  const body = rows
    .map(
      (r) => `<tr class="row" data-slug="${esc(r.slug)}">
      <td>${r.rank}</td>
      <td class="l"><span class="name">${esc(r.name)}</span> <span class="slug">${esc(r.slug)}</span>${r.parent_token_note ? ' <span class="note" title="Parent token already trades — see the detail view">parent token</span>' : ''}</td>
      <td class="l cat">${esc(r.category ?? '—')}</td>
      <td>${money(r.tvl_usd)}</td>
      <td class="${cls7d(r.change_7d)}">${pct(r.change_7d)}</td>
      <td>${ageText(r.age_days)}</td>
      <td class="odds">${r.launch_odds.toFixed(4)}</td>
      <td>${money(r.value_at_launch_usd)}</td>
      <td class="ev">${money(r.implied_value_usd)}</td>
      <td class="l range" title="${money(r.range_low_usd)} – ${money(r.range_high_usd)}">${moneyShort(r.range_low_usd)} – ${moneyShort(r.range_high_usd)}</td>
      <td class="l"><span class="verdict ${r.verdict}">${r.verdict}</span></td>
      <td>${money2(r.net_per_hour_usd)}</td></tr>`,
    )
    .join('');
  return `<div class="count">${rows.length} rows shown · rank is the model's order (expected value, fitted value × launch odds); the table may be re-sorted without changing any rank</div>
  <table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

function controls(state) {
  const cats = [...new Set(R.rows.map((r) => r.category).filter(Boolean))].sort();
  const opt = (v, cur, label) => `<option value="${esc(v)}"${v === cur ? ' selected' : ''}>${esc(label ?? v)}</option>`;
  return `<div class="controls">
    <div><label for="q">Search</label><input id="q" type="search" value="${esc(state.q)}" placeholder="name or slug"></div>
    <div><label for="category">Category</label><select id="category">${opt('', state.category, 'All categories')}${cats.map((c) => opt(c, state.category)).join('')}</select></div>
    <div><label for="set">Set</label><select id="set">${opt('all', state.set, 'Whole board')}${opt('watchlist', state.set, 'Watchlist only')}${opt('early', state.set, 'Early finds only')}</select></div>
    <div><label for="sort">Sort by</label><select id="sort">
      ${opt('rank', state.sort, 'Rank')}${opt('ev', state.sort, 'Expected value')}${opt('tvl', state.sort, 'TVL')}${opt('change', state.sort, '7d change')}${opt('age', state.sort, 'Age')}${opt('odds', state.sort, 'Launch odds')}${opt('net', state.sort, 'Net $/h')}
    </select></div>
  </div>`;
}

// ------------------------------------------------------------------ model panels
function valuePanel() {
  const v = R.value;
  return `<section class="panel"><h2>Value at launch — a fitted line, not a guess</h2>
  <div class="formula">log<sub>10</sub>(mcap) = <b>${v.intercept.toFixed(4)}</b> + <b>${v.slope.toFixed(4)}</b> × log<sub>10</sub>(TVL)</div>
  <p class="small muted">Ordinary least squares on the ${v.peers} protocols that already record a token with a market cap (exchanges excluded: the board never ranks one). A pre-token protocol's value at launch is that line read at its own TVL. Coefficients are published rounded to 4 decimals and every fitted value is read from the rounded line, so the board can be recomputed from this page.</p>
  <div class="kv"><span class="k">Leave-one-out error</span><span class="v">RMSE ×${v.loo_rmse_x.toFixed(2)} · MdAE ×${v.loo_mdae_x.toFixed(2)}</span></div>
  <div class="kv"><span class="k">Walk-forward error</span><span class="v">RMSE ×${v.wf_rmse_x.toFixed(2)} · MdAE ×${v.wf_mdae_x.toFixed(2)}</span></div>
  <div class="kv"><span class="k">Walk-forward sample</span><span class="v">${v.wf_dated} dated peers — ${v.wf_train} train / ${v.wf_test} test</span></div>
  <div class="kv"><span class="k">Flat baseline (median ratio, LOO)</span><span class="v">×${v.flat_x.toFixed(2)}</span></div>
  <div class="kv"><span class="k">Residual range (P25 / P75)</span><span class="v">×${v.resid_p25.toFixed(3)} / ×${v.resid_p75.toFixed(3)}</span></div>
  <p class="small muted">RMSE and MdAE are shown side by side on purpose: the log-space RMSE is dominated by a few extreme peers (the mcap/TVL ratios span 0.01×–400×), the median absolute error is the typical miss. Each row's P25–P75 range is its expected value scaled by those residual factors.</p></section>`;
}

function oddsPanel() {
  const o = R.odds;
  const bands = o.calibration
    .map((b) => `<tr><td class="l">${esc(b.band)}</td><td>${b.n}</td><td>${b.mean_pred.toFixed(4)}</td><td>${b.obs_rate.toFixed(4)}</td></tr>`)
    .join('');
  return `<section class="panel"><h2>Launch odds — logistic, on clean labels</h2>
  <div class="formula">odds = σ( β<sub>0</sub> + β<sub>1</sub>·age<sub>years</sub> + β<sub>2</sub>·log<sub>10</sub>(chains) + category dummies )</div>
  <p class="small muted">Trained on ${o.train_rows} protocols: ${o.positives} that record a token on CoinGecko against ${o.train_rows - o.positives} that record no token at all. The ${R.counts.symbol_only} protocols carrying a symbol but no CoinGecko id and no market cap are <b>excluded from training</b> — they already have a token somewhere, and counting them as "no launch" (the earlier radar-2 label) taught the model that large tokenised protocols are still waiting. Features were kept only if they improved both held-out tests; TVL, growth and every later candidate failed that rule (see the rejection log).</p>
  <div class="kv"><span class="k">Base rate / base Brier</span><span class="v">${o.base_rate.toFixed(4)} / ${o.base_brier.toFixed(4)}</span></div>
  <div class="kv"><span class="k">5-fold CV Brier</span><span class="v">${o.cv_brier.toFixed(4)} (BSS +${(o.cv_bss * 100).toFixed(2)}%)</span></div>
  <div class="kv"><span class="k">Walk-forward Brier</span><span class="v">${o.wf_brier.toFixed(4)} (BSS +${(o.wf_bss * 100).toFixed(2)}%, ${o.wf_train} train / ${o.wf_test} test)</span></div>
  <div class="kv"><span class="k">Calibration error (out-of-fold)</span><span class="v">${o.calib_err.toFixed(4)}</span></div>
  <div class="kv"><span class="k">Category dummies</span><span class="v">${o.categories.length}: ${o.categories.map(esc).join(', ')}</span></div>
  <h3>Calibration — predicted vs observed, out-of-fold</h3>
  <table><thead><tr><th class="l">Band</th><th>n</th><th>Mean predicted</th><th>Observed rate</th></tr></thead><tbody>${bands}</tbody></table></section>`;
}

function methodPanel() {
  return `<section class="panel wide"><h2>Method, and what was tried and rejected</h2>
  <p><code>parseSnapshot</code> validates the sealed snapshot; <code>fitValue</code> fits the value line on the 119 peers and scores it leave-one-out and walk-forward; <code>fitOdds</code> fits the logistic odds on the pattern-A population with leak-free validation (category dummies defined inside each training fold and window only, at a 4% share of training rows); <code>parentFlagged</code> sets aside the parent-token class by a deterministic slug-stem rule; <code>buildBoard</code> ranks watchlist + early rows by expected value; <code>farmSteps</code> writes each row's plan and <code>farmEconomics</code> prices it. No protocol name is special-cased anywhere: the same functions score every row.</p>
  <h3>Rejection log — every candidate was held to both held-out tests</h3>
  <ul class="tight">
    <li><b>Odds labels by symbol (variant B):</b> CV BSS 14.5% but novel-symbol walk-forward BSS −5.4%, and −83.5% scored against the CoinGecko label. Rejected: it changes the target from "launches a token" to "has a symbol today", and its walk-forward gain was a mixture effect of symbols straddling the split.</li>
    <li><b>Odds labels by symbol with 1/k duplicate weights (variant C):</b> novel-symbol BSS only +1.8%, −44.2% against the CoinGecko label. Rejected, same reason.</li>
    <li><b>Odds + log<sub>10</sub>(TVL):</b> CV BSS 13.25%, walk-forward 2.10% — both worse on clean labels. TVL does not come back once the false negatives are removed. <b>+ category-relative TVL:</b> 13.32% / 2.11%, rejected. <b>+ age²:</b> walk-forward collapses to −1.60%, rejected. <b>+ chains ≥ 2 flag:</b> 13.67% / 3.32%, no gain, rejected.</li>
    <li><b>Value, robust fits:</b> Huber improves LOO/WF by under 2% (×8.00/×3.34, ×8.72/×2.16) — inside noise, rejected; L1 is worse on all four measures, rejected. <b>TVL quadratic, pass-through dummy, train-side dust exclusion:</b> mixed or worse on the fixed 119-peer evaluation, all rejected. The value model stays one line in TVL.</li>
    <li><b>Value terms from the first build:</b> growth, age, chain count and category dummies each failed leave-one-out or walk-forward (category dummies: LOO ×8.23→×9.00, WF ×9.08→×10.73) and were dropped then.</li>
  </ul>
  <h3>Leakage audit</h3>
  <p class="small">Category dummies are defined from each fold's and window's training rows only. The cost of the leak this removes was measured on rejected variant B: defining categories on all rows inflated its walk-forward BSS from 3.3% to 7.3%. Pattern A's 500 training rows contain no duplicated symbols, so its row-wise folds cannot leak by symbol either. One documented distortion is kept and named rather than hidden: aave-v2 sits in the peer set carrying its parent AAVE's market cap; no two peers share a market-cap value, and the evaluation rule never drops a peer.</p>
  <h3>A reader's caution on two top rows</h3>
  <p class="small">USDD (a CDP) and Plume Vaults belong to project families associated with tokens that already trade. The stem rule in <code>parentFlagged</code> does not catch them — no symbol-bearing slug shares their stem — so they stay ranked on their record. The radar reports what DefiLlama records: a protocol here "records no token", which is never proof it has none.</p></section>`;
}

function farmPanel() {
  return `<section class="panel"><h2>Farm economics — the stated assumptions</h2>
  <div class="kv"><span class="k">Ticket</span><span class="v">$5,000 — sizes the steps only</span></div>
  <div class="kv"><span class="k">Expected payout</span><span class="v">EV × 1e-5 (10% pool ÷ 10,000 farmers)</span></div>
  <div class="kv"><span class="k">Gas per transaction</span><span class="v">Ethereum $8 · L2 $1 · Solana $0.05 · BSC/Avalanche $0.50 · Polygon $0.10 · other $2</span></div>
  <div class="kv"><span class="k">Hold</span><span class="v">90 days under 6 months old · 45 under a year · else 30</span></div>
  <div class="kv"><span class="k">Time</span><span class="v">70 minutes of setup/claim/log + 10 minutes a week</span></div>
  <div class="kv"><span class="k">Verdict</span><span class="v">Farm ≥ $10/h · Marginal ≥ $2/h · else Skip</span></div>
  <p class="small muted">The ticket never enters the payout: it is the step-size and gas-ratio reference that splits each plan into a $3,000 first-chain step and a $2,000 second-chain step, priced at those chains' gas. Fees are the plan's own transactions (fund, act, second chain, one action a week over the hold, claim); net $/h is (payout − fees) ÷ hours, from <code>farmEconomics</code>, and the steps in each row's plan are the very steps those fees and minutes count.</p></section>`;
}

function flaggedPanel() {
  const rowOf = (f) => {
    const boardRow = R.rows.find((r) => r.slug === f.slug);
    const watch = f.on_watchlist ? ` <span class="note">watchlist — ranked #${boardRow ? boardRow.rank : '?'} with a note</span>` : '';
    const parent = f.matched_symbol ? `${esc(f.matched_symbol)} <span class="slug">via ${esc(f.matched_slug)}</span>` : '—';
    return `<tr><td class="l"><span class="name">${esc(f.name)}</span> <span class="slug">${esc(f.slug)}</span>${watch}</td><td class="l cat">${esc(f.category ?? '—')}</td><td>${money(f.tvl_usd)}</td><td class="l">${parent}</td></tr>`;
  };
  const body = R.flagged.map(rowOf).join('');
  return `<section class="panel"><h2>The parent-token class — set aside, not ranked</h2>
  <p class="small muted">These ${R.flagged.length} pre-token protocols share a slug stem with a symbol-bearing protocol: a second product of a project that already has a token is not a launch still to come, so <code>parentFlagged</code> holds them out of the ranking. The one watchlist member stays on the board, flagged, because coverage of the watchlist is the gate's floor. One documented collision is excluded by name in the code: nexus-btc's only stem match is an unrelated insurance protocol.</p>
  <table class="flagtable"><thead><tr><th class="l">Protocol</th><th class="l">Category</th><th>TVL</th><th class="l">Parent token</th></tr></thead><tbody>${body}</tbody></table></section>`;
}

function livePanel() {
  const body = R.live
    .map(
      (r) => `<tr><td class="l"><span class="name">${esc(r.name)}</span> <span class="slug">${esc(r.slug)}</span></td><td class="l cat">${esc(r.category ?? '—')}</td><td>${money(r.tvl_usd)}</td><td>${money(r.mcap_usd)}</td><td class="${cls7d(r.change_7d)}">${pct(r.change_7d)}</td></tr>`,
    )
    .join('');
  return `<section class="panel wide"><h2>Live tokens — for comparison, never ranked</h2>
  <p class="small muted">The ${R.live.length} largest token-bearing protocols by market cap. Their tokens already trade, so the market's own value stands in place of any model: they are shown apart from the board, exactly so the board's pre-token claim is never mixed with prices that exist.</p>
  <table><thead><tr><th class="l">Protocol</th><th class="l">Category</th><th>TVL</th><th>Market cap</th><th>7d</th></tr></thead><tbody>${body}</tbody></table></section>`;
}

// ------------------------------------------------------------------ detail view
function detailDialog(r) {
  const v = R.value;
  const o = R.odds;
  const logTvl = Math.log10(r.tvl_usd);
  const ageYears = ((r.age_days ?? 365) / 365).toFixed(2);
  const logChains = Math.log10(Math.max(1, r.chains.length));
  const catIdx = o.categories.indexOf(r.category ?? 'Other');
  let z = o.beta[0] + o.beta[1] * ((r.age_days ?? 365) / 365) + o.beta[2] * logChains;
  let catTerm = 'no dummy (category below the 4% share or the residual class)';
  if (catIdx >= 0) {
    z += o.beta[3 + catIdx];
    catTerm = `dummy ${esc(r.category ?? 'Other')} = 1, β ${o.beta[3 + catIdx].toFixed(4)}`;
  }
  const oddsCalc = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  const peers = [...R.peers]
    .sort((a, b) => Math.abs(Math.log10(a.tvl_usd) - logTvl) - Math.abs(Math.log10(b.tvl_usd) - logTvl))
    .slice(0, 4);
  const peerRows = peers
    .map((p) => `<tr><td class="l">${esc(p.name)}</td><td>${money(p.tvl_usd)}</td><td>${money(p.mcap_usd)}</td><td>${money(p.fitted_usd)}</td><td>×${(p.mcap_usd / p.fitted_usd).toFixed(2)}</td></tr>`)
    .join('');
  const steps = r.farm_steps.map((s) => `<li>${esc(s)}</li>`).join('');
  return `<div class="overlay"><div class="dialog" role="dialog" aria-label="Detail for ${esc(r.name)}">
    <button class="close" id="closeDetail">Close ×</button>
    <h2>#${r.rank} ${esc(r.name)}</h2>
    <p class="meta"><b>${esc(r.slug)}</b> · ${esc(r.category ?? 'no category')} · TVL <b>${money(r.tvl_usd)}</b> · 7d <span class="${cls7d(r.change_7d)}">${pct(r.change_7d)}</span> · listed ${esc(r.listed_at ?? 'unknown')} (age ${ageText(r.age_days)}) · chains: ${r.chains.map(esc).join(', ') || 'none recorded'}</p>
    ${r.parent_token_note ? `<p class="note">${esc(r.parent_token_note)}</p>` : ''}
    <h3>Check this row by hand</h3>
    <div class="trace">
      <div class="step">TVL ${money(r.tvl_usd)} <span class="arrow">→</span> log<sub>10</sub>(TVL) = ${logTvl.toFixed(4)}</div>
      <div class="step">Value = 10<sup>(${v.intercept.toFixed(4)} + ${v.slope.toFixed(4)} × ${logTvl.toFixed(4)})</sup> = <b>${money(r.value_at_launch_usd)}</b></div>
      <div class="step">Odds: age ${ageYears} y (β ${o.beta[1].toFixed(4)}), log<sub>10</sub>(${r.chains.length} chains) = ${logChains.toFixed(4)} (β ${o.beta[2].toFixed(4)}), ${catTerm}, intercept β ${o.beta[0].toFixed(4)} <span class="arrow">→</span> z = ${z.toFixed(4)}, σ(z) = ${oddsCalc.toFixed(4)} = <b class="odds">${r.launch_odds.toFixed(4)}</b></div>
      <div class="step">Expected value = ${money(r.value_at_launch_usd)} × ${r.launch_odds.toFixed(4)} = <b class="ev">${money(r.implied_value_usd)}</b> · P25–P75 ${money(r.range_low_usd)} – ${money(r.range_high_usd)}</div>
      <div class="step">Farm: payout ${money2(r.payout_usd)} (EV × 1e-5) − fees ${money2(r.fees_usd)} over ${r.hours.toFixed(2)} h = <b>${money2(r.net_per_hour_usd)}/h</b> → <span class="verdict ${r.verdict}">${r.verdict}</span></div>
    </div>
    <h3>Nearest fitted peers — the model's line against real tokens</h3>
    <table><thead><tr><th class="l">Peer</th><th>TVL</th><th>Actual mcap</th><th>Model value</th><th>Actual ÷ model</th></tr></thead><tbody>${peerRows}</tbody></table>
    <h3>Farm plan</h3>
    <ol class="steps">${steps}</ol>
  </div></div>`;
}

// ------------------------------------------------------------------ render
function render() {
  const state = readHash();
  const detail = state.p ? R.rows.find((r) => r.slug === state.p) : null;
  main.innerHTML = `
    <h1>Token Launch <span class="rad">Radar</span></h1>
    <p class="meta">Pre-token protocols ranked by expected value — fitted value at launch × launch odds — from the sealed DefiLlama snapshot of <b>${esc(R.as_of)}</b> (${esc(R.source)}). A protocol here <b>records no token</b>; that is DefiLlama's record, not proof none exists. Model <b>${esc(R.model_version)}</b>.</p>
    <div class="strip">
      <span><span class="lbl">Snapshot:</span> ${R.counts.protocols} protocols = ${R.counts.pre_token} record no token + ${R.counts.symbol_only} symbol-only + ${R.counts.token_bearing} token-bearing</span>
      <span><span class="lbl">Board:</span> ${R.board_size} rows (${R.watchlist_size} watchlist + ${R.early_size} early) · ${R.live_size} live set aside · ${R.flagged_size} in the parent-token class</span>
      <span><span class="lbl">Recomputed on this page:</span> <span class="ok">${agree} of ${R.rows.length} rows agree</span> · checksum <span class="mono">${R.board_checksum}</span> ${sumOk ? '<span class="ok">matches the model</span>' : '<span class="down">differs from the model</span>'}</span>
    </div>
    ${controls(state)}
    ${boardTable(state)}
    <div class="grid">${valuePanel()}${oddsPanel()}${methodPanel()}${farmPanel()}${flaggedPanel()}${livePanel()}</div>
    <footer>Built by one deterministic program from the snapshot alone: no network, no hand-kept names, no timestamps in the output. Two runs write the same bytes.</footer>
    ${detail ? detailDialog(detail) : ''}`;
  main.setAttribute('aria-busy', 'false');
  const q = document.getElementById('q');
  const category = document.getElementById('category');
  const set = document.getElementById('set');
  const sort = document.getElementById('sort');
  if (q) q.addEventListener('input', () => { const s = readHash(); s.q = q.value; writeHash(s); const nq = document.getElementById('q'); if (nq) { nq.focus(); nq.setSelectionRange(nq.value.length, nq.value.length); } });
  if (category) category.addEventListener('change', () => { const s = readHash(); s.category = category.value; writeHash(s); });
  if (set) set.addEventListener('change', () => { const s = readHash(); s.set = set.value; writeHash(s); });
  if (sort) sort.addEventListener('change', () => { const s = readHash(); s.sort = sort.value; writeHash(s); });
  for (const tr of main.querySelectorAll('tr.row')) tr.addEventListener('click', () => { const s = readHash(); s.p = tr.getAttribute('data-slug') || ''; writeHash(s); });
  const close = document.getElementById('closeDetail');
  if (close) close.addEventListener('click', () => { const s = readHash(); s.p = ''; writeHash(s); });
}
window.addEventListener('hashchange', render);
render();
