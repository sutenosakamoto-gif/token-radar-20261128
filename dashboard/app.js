// Token Radar's dashboard, radar-3. It reads window.RADAR (written beside dashboard/ by
// main.ts) and renders the ranked board, a filterable table, a per-protocol detail dialog
// with the fitted model's own terms and the protocol's farm plan, and the live-token view.
// No network: every byte it shows is in data.js. The page recomputes each row's expected
// value from the value and odds it carries and checks the board's ranks and checksum, so
// the page's code and the board's data are visibly the same arithmetic.
(function () {
  'use strict';

  var DATA = window.RADAR;
  if (!DATA) return;
  var app = document.getElementById('board');
  var state = { q: '', category: 'all', chain: 'all', scope: 'all', sort: 'implied', dir: -1, selected: null };
  var usd = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
  function fmtUsd(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return '$' + Math.round(n / 1e3) + 'K';
    return usd.format(n);
  }
  function fmtPct(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    return (n > 0 ? '+' : '') + n.toFixed(2) + '%';
  }
  function fmtAge(days) {
    if (days === null || days === undefined) return 'unknown';
    if (days >= 365) return (days / 365).toFixed(1) + 'y';
    return Math.max(0, Math.round(days)) + 'd';
  }
  function fmtOdds(o) { return (o * 100).toFixed(1) + '%'; }

  function el(tag, attrs) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === 'class') node.className = attrs[k];
        else if (k === 'text') node.textContent = attrs[k];
        else if (k === 'html') node.innerHTML = attrs[k];
        else if (k.slice(0, 2) === 'on') node.addEventListener(k.slice(2), attrs[k]);
        else if (attrs[k] !== null && attrs[k] !== undefined) node.setAttribute(k, attrs[k]);
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      var child = arguments[i];
      if (child === null || child === undefined) continue;
      if (Array.isArray(child)) child.forEach(function (c) { if (c) node.appendChild(c); });
      else if (typeof child === 'string') node.appendChild(document.createTextNode(child));
      else node.appendChild(child);
    }
    return node;
  }

  // Integrity: recompute expected value = round(value at launch x launch odds) for every
  // row, check ranks 1..N and non-increasing implied values, and recompute the FNV-1a
  // checksum over slug:implied pairs that main.ts wrote.
  function fnv(rows) {
    var h = 0x811c9dc5;
    var text = rows.map(function (r) { return r.slug + ':' + r.implied_value_usd + ';'; }).join('');
    for (var i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return ('0000000' + h.toString(16)).slice(-8);
  }
  function integrity() {
    var rows = DATA.rows;
    var bad = 0;
    var mono = true;
    for (var i = 0; i < rows.length; i++) {
      if (rows[i].rank !== i + 1) bad++;
      if (Math.round(rows[i].value_at_launch_usd * rows[i].launch_odds) !== rows[i].implied_value_usd) bad++;
      if (i > 0 && rows[i].implied_value_usd > rows[i - 1].implied_value_usd) mono = false;
    }
    var sum = fnv(rows);
    return { bad: bad, mono: mono, sum: sum, match: sum === DATA.checksum };
  }

  function readHash() {
    var hash = window.location.hash.replace(/^#/, '');
    if (!hash) return;
    var params = new URLSearchParams(hash);
    if (params.get('q')) state.q = params.get('q');
    if (params.get('p')) state.selected = params.get('p');
    if (params.get('category')) state.category = params.get('category');
    if (params.get('chain')) state.chain = params.get('chain');
    if (params.get('scope')) state.scope = params.get('scope');
  }
  function writeHash() {
    var params = new URLSearchParams();
    if (state.q) params.set('q', state.q);
    if (state.category !== 'all') params.set('category', state.category);
    if (state.chain !== 'all') params.set('chain', state.chain);
    if (state.scope !== 'all') params.set('scope', state.scope);
    if (state.selected) params.set('p', state.selected);
    var next = params.toString();
    if (next) window.history.replaceState(null, '', '#' + next);
    else window.history.replaceState(null, '', window.location.pathname + window.location.search);
  }

  function isWatch(r) { return r.on_watchlist === true; }
  function rows() {
    var q = state.q.trim().toLowerCase();
    return DATA.rows.filter(function (r) {
      if (state.scope === 'watchlist' && !isWatch(r)) return false;
      if (state.scope === 'early' && isWatch(r)) return false;
      if (state.category !== 'all' && (r.category || 'Other') !== state.category) return false;
      if (state.chain !== 'all' && (r.chains || []).indexOf(state.chain) < 0) return false;
      if (!q) return true;
      var hay = [r.name, r.slug, r.category, (r.chains || []).join(' ')].join(' ').toLowerCase();
      return hay.indexOf(q) >= 0;
    });
  }
  function sortedRows(list) {
    var key = state.sort;
    return list.slice().sort(function (a, b) {
      var av, bv;
      if (key === 'tvl') { av = a.tvl_usd; bv = b.tvl_usd; }
      else if (key === 'growth') { av = a.change_7d === null ? -Infinity : a.change_7d; bv = b.change_7d === null ? -Infinity : b.change_7d; }
      else if (key === 'age') { av = a.age_days === null ? Infinity : a.age_days; bv = b.age_days === null ? Infinity : b.age_days; }
      else if (key === 'rank') { av = a.rank; bv = b.rank; }
      else { av = a.implied_value_usd; bv = b.implied_value_usd; }
      if (av < bv) return -state.dir;
      if (av > bv) return state.dir;
      return a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0;
    });
  }

  function header() {
    return el('header', { class: 'top' },
      el('div', { class: 'brand' }, el('span', { class: 'mark' }), el('span', { class: 'brand-name', text: 'Token Radar' })),
      el('div', { class: 'top-meta' },
        el('span', { text: 'Snapshot ' + DATA.as_of }),
        el('span', { text: 'DefiLlama protocol index' }),
        el('span', { text: DATA.model_version + ' model' })
      )
    );
  }

  function lede() {
    var c = DATA.counts;
    return el('section', { class: 'lede' },
      el('div', null,
        el('h1', { text: DATA.watchlist_size + ' watchlist protocols, ranked by expected value' }),
        el('p', { text: 'The watchlist is the floor: every protocol with at least $' + Math.round(DATA.floor_usd / 1e6) + 'M of TVL that records no token. The early radar adds ' + DATA.early_size + ' pre-token protocols below that floor. Expected value is the fitted value at launch times the fitted launch odds; it is a model, not a promise.' })
      ),
      el('div', { class: 'facts' },
        el('div', { class: 'fact' }, el('span', { text: 'Watchlist covered' }), el('b', { text: DATA.watchlist_size + ' / ' + DATA.watchlist_size })),
        el('div', { class: 'fact' }, el('span', { text: 'Pre-token rows scored' }), el('b', { text: String(DATA.board_size) })),
        el('div', { class: 'fact' }, el('span', { text: 'Early rows below the floor' }), el('b', { text: String(DATA.early_size) })),
        el('div', { class: 'fact' }, el('span', { text: 'Live-token protocols set aside' }), el('b', { text: String(DATA.live_size) })),
        el('div', { class: 'fact' }, el('span', { text: 'Parent-token flags set aside' }), el('b', { text: String(c.parent_flagged) }))
      )
    );
  }

  function strip() {
    var chk = integrity();
    var c = DATA.counts;
    return el('div', { class: 'strip' },
      el('span', null, 'Universe: ', el('b', { text: String(c.total) + ' protocols' })),
      el('span', null, 'records no token: ', el('b', { text: String(c.pre_token) })),
      el('span', null, 'symbol only, no market cap: ', el('b', { text: String(c.symbol_only) })),
      el('span', null, 'token already trades: ', el('b', { text: String(c.token_bearing) })),
      el('span', null, 'watchlist: ', el('b', { text: String(c.watchlist) })),
      el('span', null, 'rankable pre-token: ', el('b', { text: String(c.rankable) })),
      el('span', null, 'parent-flagged: ', el('b', { text: String(c.parent_flagged) })),
      el('span', null, 'recomputed ', el('b', { text: String(c.board) + ' rows' }), chk.bad === 0 && chk.mono ? el('span', { class: 'ok', text: ' — all agree' }) : el('span', { text: ' — ' + chk.bad + ' mismatch' })),
      el('span', null, 'checksum ', el('b', { text: DATA.checksum }), chk.match ? el('span', { class: 'ok', text: ' — matches' }) : el('span', { text: ' — differs' }))
    );
  }

  function controls() {
    var categories = Array.from(new Set(DATA.rows.map(function (r) { return r.category || 'Other'; }))).sort();
    var chains = Array.from(new Set(DATA.rows.reduce(function (acc, r) { return acc.concat(r.chains || []); }, []))).sort();
    var search = el('input', { type: 'search', id: 'q', placeholder: 'Search name, category or chain', value: state.q, 'aria-label': 'Search the board' });
    search.addEventListener('input', function () { state.q = search.value; writeHash(); render(); });
    var catSel = el('select', { id: 'category', 'aria-label': 'Filter by category' },
      el('option', { value: 'all', text: 'All categories' }),
      categories.map(function (c) { return el('option', { value: c, text: c, selected: c === state.category ? 'selected' : null }); })
    );
    catSel.addEventListener('change', function () { state.category = catSel.value; writeHash(); render(); });
    var chainSel = el('select', { id: 'chain', 'aria-label': 'Filter by chain' },
      el('option', { value: 'all', text: 'All chains' }),
      chains.map(function (c) { return el('option', { value: c, text: c, selected: c === state.chain ? 'selected' : null }); })
    );
    chainSel.addEventListener('change', function () { state.chain = chainSel.value; writeHash(); render(); });
    function tab(scope, label) {
      return el('button', { type: 'button', 'aria-pressed': state.scope === scope ? 'true' : 'false', text: label, onclick: function () { state.scope = scope; writeHash(); render(); } });
    }
    var liveTab = el('button', { type: 'button', 'aria-pressed': state.scope === 'live' ? 'true' : 'false', text: 'Live token', onclick: function () { state.scope = 'live'; writeHash(); render(); } });
    return el('div', { class: 'controls' },
      el('div', { class: 'field' }, el('label', { for: 'q', text: 'Search' }), search),
      el('div', { class: 'field' }, el('label', { for: 'category', text: 'Category' }), catSel),
      el('div', { class: 'field' }, el('label', { for: 'chain', text: 'Chain' }), chainSel),
      el('div', { class: 'field' }, el('span', { class: 'sub', text: 'Scope' }), el('div', { class: 'tabs' }, tab('all', 'All pre-token'), tab('watchlist', 'Watchlist'), tab('early', 'Early'), liveTab)),
      el('span', { class: 'count', text: state.scope === 'live' ? DATA.live.length + ' live-token protocols' : rows().length + ' rows shown' })
    );
  }

  function sortHeader(key, label) {
    return el('th', { scope: 'col' },
      el('button', { type: 'button', onclick: function () { if (state.sort === key) state.dir = -state.dir; else { state.sort = key; state.dir = -1; } render(); } },
        label,
        state.sort === key ? el('span', { 'aria-hidden': 'true', text: state.dir < 0 ? ' v' : ' ^' }) : null
      )
    );
  }

  function boardTable() {
    var list = sortedRows(rows());
    if (list.length === 0) {
      return el('div', { class: 'panel' }, el('div', { class: 'empty' },
        el('h2', { text: 'No protocol matches that filter' }),
        el('p', { text: 'Clear the search or pick another category to see the board again.' }),
        el('button', { class: 'button primary', type: 'button', text: 'Clear filters', onclick: function () { state.q = ''; state.category = 'all'; state.chain = 'all'; state.scope = 'all'; writeHash(); render(); } })
      ));
    }
    var max = list[0].implied_value_usd || 1;
    var tbody = el('tbody');
    list.forEach(function (r) {
      var growth = r.change_7d === null ? 'n/a' : fmtPct(r.change_7d);
      var growthClass = r.change_7d === null ? '' : r.change_7d >= 0 ? 'pos' : 'neg';
      var tr = el('tr', {
        'data-selected': state.selected === r.slug ? 'true' : 'false',
        tabindex: '0',
        onclick: function () { openDetail(r.slug); },
        onkeydown: function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openDetail(r.slug); } }
      },
        el('td', { class: 'num', text: String(r.rank) }),
        el('td', null, el('div', { class: 'name' },
          el('b', { text: r.name }),
          el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') + (r.parent_token_note ? ' · parent token exists' : '') })
        )),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + growthClass, text: growth }),
        el('td', { class: 'num', text: fmtAge(r.age_days) }),
        el('td', { class: 'num', text: fmtOdds(r.launch_odds) }),
        el('td', { class: 'num', text: fmtUsd(r.value_at_launch_usd) }),
        el('td', null, el('div', { class: 'implied' },
          el('div', { class: 'bar', 'aria-hidden': 'true' }, el('i', { style: 'width:' + Math.max(3, Math.round((r.implied_value_usd / max) * 100)) + '%' })),
          el('span', { class: 'num', text: fmtUsd(r.implied_value_usd) })
        )),
        el('td', { class: 'num', text: fmtUsd(r.value_p25_usd) + ' - ' + fmtUsd(r.value_p75_usd) }),
        el('td', null, el('span', { class: 'verdict ' + r.farm_verdict.toLowerCase(), text: r.farm_verdict }))
      );
      tbody.appendChild(tr);
    });
    return el('div', { class: 'panel' },
      el('div', { class: 'table-wrap' },
        el('table', null,
          el('caption', { class: 'sub', text: 'Pre-token protocols, strongest expected value first. Select a row for its model and farm plan.' }),
          el('thead', null, el('tr', null,
            sortHeader('rank', 'Rank'),
            sortHeader('name', 'Protocol'),
            sortHeader('tvl', 'TVL'),
            sortHeader('growth', '7d'),
            sortHeader('age', 'Age'),
            el('th', { scope: 'col', text: 'Launch odds' }),
            el('th', { scope: 'col', text: 'Value at launch' }),
            sortHeader('implied', 'Expected value'),
            el('th', { scope: 'col', text: 'P25-P75' }),
            el('th', { scope: 'col', text: 'Farm' })
          )),
          tbody
        )
      )
    );
  }

  function liveTable() {
    var tbody = el('tbody');
    DATA.live.forEach(function (r) {
      tbody.appendChild(el('tr', null,
        el('td', { class: 'num', text: 'live' }),
        el('td', null, el('div', { class: 'name' }, el('b', { text: r.name }), el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') }))),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + (r.change_7d !== null && r.change_7d >= 0 ? 'pos' : 'neg'), text: fmtPct(r.change_7d) }),
        el('td', { class: 'num', text: fmtUsd(r.mcap_usd) }),
        el('td', null, el('span', { class: 'status', text: 'already trades' }))
      ));
    });
    return el('div', { class: 'panel' },
      el('div', { class: 'table-wrap' },
        el('table', null,
          el('caption', { class: 'sub', text: 'Token already trades — for comparison, not ranked. These protocols already trade, so their market cap is a fact, not a model. They are set aside from the pre-token ranking.' }),
          el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Status' }), el('th', { scope: 'col', text: 'Protocol' }), el('th', { scope: 'col', text: 'TVL' }), el('th', { scope: 'col', text: '7d' }), el('th', { scope: 'col', text: 'Market cap' }), el('th', { scope: 'col', text: 'Token' }))),
          tbody
        )
      )
    );
  }

  function skill(bss) { return (bss >= 0 ? '+' : '') + (bss * 100).toFixed(1) + '%'; }

  function modelPanel() {
    var v = DATA.value_fit;
    var o = DATA.odds_fit;
    var f = DATA.farm;
    var calib = o.calibration.map(function (b) { return b.mean_pred.toFixed(2) + ' -> ' + b.obs_rate.toFixed(2) + ' (n=' + b.n + ')'; }).join('; ');
    return el('section', { class: 'panel model' },
      el('h2', { text: 'How expected value is computed' }),
      el('p', { class: 'sub', text: 'Every row is scored by two functions fitted on the snapshot itself. No protocol name is special-cased in scoring, and no row is hand-picked. A protocol records no token when its DefiLlama entry carries no market cap, no CoinGecko id and no symbol; that record is not proof it has none.' }),
      el('div', { class: 'formula' },
        'impliedValue: log10(value at launch) = ' + v.intercept + ' + ' + v.slope + ' x log10(tvl_usd), fitted on ' + v.peers + ' token-bearing peers that record a market cap (exchanges excluded).'
      ),
      el('div', { class: 'formula' },
        'launchOdds: logistic on age in years, log10(chain count) and a category term, fitted on the ' + o.train_rows + ' protocols that settle the question: the ones that record a token and the ones that record none. The ' + o.excluded_rows + ' protocols that carry a symbol but no CoinGecko id and no market cap are excluded from training — they plainly have a token the snapshot cannot price. radar-2 counted them as no-token rows, which contradicted the model\'s own pre-token definition; radar-3 fixes that label error.'
      ),
      el('div', { class: 'formula' },
        'expected value = value at launch x launch odds. P25-P75 is the expected value times the value fit residuals\' 25th and 75th percentiles (' + v.p25_factor + 'x to ' + v.p75_factor + 'x).'
      ),
      el('table', null, el('tbody', null,
        el('tr', null, el('td', { text: 'Value fit, leave-one-out (' + v.peers + ' peers)' }), el('td', { class: 'num', text: 'median error x' + v.loo_mdae_x + ' · RMSE x' + v.loo_x + ' (flat median-ratio baseline: x' + v.flat_x + ')' })),
        el('tr', null, el('td', { text: 'Value fit, walk-forward' }), el('td', { class: 'num', text: 'median error x' + v.walkforward_mdae_x + ' · RMSE x' + v.walkforward_x + ' — ' + v.wf_dated + ' of the ' + v.peers + ' peers carry a listing date (train ' + v.wf_train + ', test ' + v.wf_test + '); the rest enter the fit and the leave-one-out test only. The RMSE is outlier-led (a few peers sit 100x off the line); the median is the typical miss.' })),
        el('tr', null, el('td', { text: 'Launch odds, 5-fold cross-validation' }), el('td', { class: 'num', text: 'Brier ' + o.cv_brier + ', skill ' + skill(o.cv_bss) + ' over the base rate (base Brier ' + o.base_brier + ')' })),
        el('tr', null, el('td', { text: 'Launch odds, walk-forward' }), el('td', { class: 'num', text: 'Brier ' + o.walkforward_brier + ', skill ' + skill(o.walkforward_bss) + ' (train ' + o.wf_train + ', test ' + o.wf_test + ' dated rows; the test window holds few positives, so this skill score is the noisier of the two)' })),
        el('tr', null, el('td', { text: 'Launch odds, calibration (out-of-fold)' }), el('td', { text: 'predicted -> observed by band: ' + calib })),
        el('tr', null, el('td', { text: 'Terms tested and dropped' }), el('td', { text: 'A term is kept only if it improves both held-out tests. Value: growth, age, chains, category; a TVL quadratic term; a one-bit pass-through-asset dummy (bridges, liquid staking, wrapped and custodied assets); a train-side-only exclusion of sub-$1M peers; robust Huber and L1 losses; symbol-aggregated training. Odds: TVL and growth; on the corrected labels, TVL again, category-relative TVL, an age-squared term and a multi-chain flag. Each failed at least one held-out test, most of them both.' })),
        el('tr', null, el('td', { text: 'Label definitions tested and rejected' }), el('td', { text: 'Counting the symbol-only protocols as token-bearing (with or without duplicate-symbol weights) was rejected: its walk-forward gain was a mixture effect — both its subgroups scored worse than their own base rates — and it degrades the odds for genuinely new symbols, which is the case the board exists for.' })),
        el('tr', null, el('td', { text: 'Leakage audit' }), el('td', { text: 'Category dummies are chosen inside each validation fold and window, from its training rows only, at a 4%-of-rows threshold. Chosen on all rows instead, they leaked: measured on the rejected symbol-relabel variant, that alone inflated walk-forward skill from 3.3% to 7.3%. The aave-v2 peer carries its parent AAVE market cap against a small TVL; it is documented here, not excluded — the evaluation set is never trimmed to look better.' })),
        el('tr', null, el('td', { text: 'Farm economics' }), el('td', { text: 'Ticket $' + f.ticket_usd.toLocaleString('en-US') + ': the ticket sizes the plan\'s steps and their gas only — the payout does not use it. Expected payout = expected value x 1e-5 (a ' + (f.pool_share * 100) + '% pool shared by ' + f.farmers.toLocaleString('en-US') + ' farmers), minus gas, over the plan hours. Farm at $' + f.farm_at + '/h or more, Marginal at $' + f.marginal_at + '/h or more.' }))
      )),
      el('p', { class: 'sub', text: 'Method, in code order (lib/model.ts): parseSnapshot reads the sealed snapshot; fitValue fits the value power law on the ' + v.peers + ' peers; fitOdds fits the launch odds on the ' + o.train_rows + ' training rows; parentFlagged sets the parent-token class aside; buildBoard ranks by expected value; farmSteps and farmEconomics write each row\'s plan and verdict. Snapshot ' + DATA.as_of + '. The early radar is every pre-token protocol below the watchlist floor that the flag does not claim, ranked by expected value; the live-token protocols are set aside with their market caps shown.' })
    );
  }

  function flaggedPanel() {
    var list = DATA.parent_flagged;
    if (!list.length) return null;
    var tbody = el('tbody');
    list.forEach(function (r) {
      tbody.appendChild(el('tr', null,
        el('td', null, el('div', { class: 'name' }, el('b', { text: r.name }), el('span', { class: 'sub', text: (r.category || 'Other') }))),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num', text: r.matched_symbol + ' (' + r.matched_slug + ')' }),
        el('td', null, el('span', { class: 'status', text: r.on_watchlist ? 'on the board — watchlist, flagged' : 'set aside, not ranked' }))
      ));
    });
    return el('section', { class: 'panel model' },
      el('h2', { text: 'Parent token already exists — set aside (' + list.length + ')' }),
      el('p', { class: 'sub', text: 'These pre-token protocols share the first part of their slug with a protocol that already carries a token (parentFlagged in lib/model.ts): they read as sub-protocols of a launched project, so a separate launch of their own is not the base case and they are not ranked by expected value. One documented exception to the mechanical rule: nexus-btc is not flagged — its only stem match is nexus-mutual-insurance [NXM], a different project. A watchlist protocol stays on the board under the coverage rule, flagged.' }),
      el('table', null,
        el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Protocol' }), el('th', { scope: 'col', text: 'TVL' }), el('th', { scope: 'col', text: 'Parent token' }), el('th', { scope: 'col', text: 'Status' }))),
        tbody
      )
    );
  }

  // The value formula applied to any TVL, and the fitted peers nearest a row's
  // TVL: the hand-check the detail view shows next to the row's own arithmetic.
  function modelValue(tvl) { return Math.max(1, Math.round(Math.pow(10, DATA.value_fit.intercept + DATA.value_fit.slope * Math.log10(tvl)))); }
  function neighbors(row) {
    var x = Math.log10(row.tvl_usd);
    return DATA.peers.slice().sort(function (a, b) {
      var d = Math.abs(Math.log10(a.tvl_usd) - x) - Math.abs(Math.log10(b.tvl_usd) - x);
      return d !== 0 ? d : (a.slug < b.slug ? -1 : 1);
    }).slice(0, 4).sort(function (a, b) { return b.tvl_usd - a.tvl_usd; });
  }

  var dialog = el('dialog', { class: 'detail', id: 'detail', 'aria-labelledby': 'detail-title' });
  dialog.addEventListener('close', function () { state.selected = null; writeHash(); });

  function openDetail(slug) {
    var row = DATA.rows.filter(function (r) { return r.slug === slug; })[0];
    if (!row) return;
    state.selected = slug;
    writeHash();
    dialog.textContent = '';
    var steps = row.farm_steps;
    var econ = row.farm_economics;
    var top = DATA.rows[0];
    var oddsMed = DATA.rows.slice().map(function (r) { return r.launch_odds; }).sort(function (a, b) { return a - b; })[Math.floor(DATA.rows.length / 2)];
    var why = 'Rank ' + row.rank + ' because its expected value of ' + fmtUsd(row.implied_value_usd) + ' is ' +
      (row.rank === 1 ? 'the highest on the board' : fmtUsd(top.implied_value_usd - row.implied_value_usd) + ' below rank 1') +
      ': a fitted value at launch of ' + fmtUsd(row.value_at_launch_usd) + ' times launch odds of ' + fmtOdds(row.launch_odds) +
      (row.launch_odds >= oddsMed ? ', above' : ', below') + ' the board median of ' + fmtOdds(oddsMed) + '.';
    dialog.appendChild(el('div', { class: 'detail-head' },
      el('div', null,
        el('span', { class: 'brand-name', text: 'Rank ' + row.rank + ' of ' + DATA.board_size + (row.on_watchlist ? ' — watchlist' : ' — early') }),
        el('h2', { id: 'detail-title', text: row.name }),
        el('p', { class: 'sub', text: (row.category || 'Other') + ' on ' + (row.chains && row.chains.length ? row.chains.join(', ') : 'an unnamed chain') })
      ),
      el('button', { class: 'close', type: 'button', 'aria-label': 'Close details', text: 'Close', onclick: function () { dialog.close(); } })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Expected value' }),
      el('div', { class: 'equation' },
        el('div', null, el('span', { text: 'TVL' }), el('b', { class: 'num', text: fmtUsd(row.tvl_usd) })),
        el('div', null, el('span', { text: 'Seven-day growth' }), el('b', { class: 'num', text: fmtPct(row.change_7d) })),
        el('div', null, el('span', { text: 'Age with no token' }), el('b', { class: 'num', text: fmtAge(row.age_days) })),
        el('div', null, el('span', { text: 'Value at launch (fitted)' }), el('b', { class: 'num', text: fmtUsd(row.value_at_launch_usd) })),
        el('div', null, el('span', { text: 'Launch odds (fitted)' }), el('b', { class: 'num', text: fmtOdds(row.launch_odds) })),
        el('div', null, el('span', { text: 'Expected value' }), el('b', { class: 'num', text: fmtUsd(row.implied_value_usd) })),
        el('div', null, el('span', { text: 'P25-P75 range' }), el('b', { class: 'num', text: fmtUsd(row.value_p25_usd) + ' - ' + fmtUsd(row.value_p75_usd) }))
      ),
      el('p', { class: 'sub', text: 'Model ' + DATA.model_version + ': the page recomputes this row as ' + fmtUsd(Math.round(row.value_at_launch_usd * row.launch_odds)) + (Math.round(row.value_at_launch_usd * row.launch_odds) === row.implied_value_usd ? ', the same number board.json carries.' : ', which differs from the board: the data would be stale.') + ' This is an estimate, not a price.' })
    ));
    if (row.parent_token_note) {
      dialog.appendChild(el('section', { class: 'detail-section' },
        el('h3', { text: 'Parent-token flag' }),
        el('p', { text: row.parent_token_note })
      ));
    }
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Check this row by hand' }),
      el('div', { class: 'equation' },
        el('div', null, el('span', { text: 'log10(TVL ' + fmtUsd(row.tvl_usd) + ')' }), el('b', { class: 'num', text: Math.log10(row.tvl_usd).toFixed(4) })),
        el('div', null, el('span', { text: DATA.value_fit.intercept + ' + ' + DATA.value_fit.slope + ' x log10(TVL)' }), el('b', { class: 'num', text: (DATA.value_fit.intercept + DATA.value_fit.slope * Math.log10(row.tvl_usd)).toFixed(4) })),
        el('div', null, el('span', { text: 'value at launch = 10 ^ that' }), el('b', { class: 'num', text: fmtUsd(row.value_at_launch_usd) })),
        el('div', null, el('span', { text: 'x launch odds' }), el('b', { class: 'num', text: fmtOdds(row.launch_odds) })),
        el('div', null, el('span', { text: '= expected value' }), el('b', { class: 'num', text: fmtUsd(row.implied_value_usd) })),
        el('div', null, el('span', { text: 'expected payout = EV x 1e-5' }), el('b', { class: 'num', text: fmtUsd(econ.expected_payout_usd) })),
        el('div', null, el('span', { text: 'net = (payout - $' + econ.fees_usd + ' gas) / ' + econ.hours + 'h' }), el('b', { class: 'num', text: '$' + econ.net_usd_per_hour + '/h' }))
      ),
      el('p', { class: 'sub', text: 'The value line is a power law fitted on real launches. The peers nearest this row\'s TVL, with the market caps they actually launched at and the value the same formula gives them:' }),
      el('div', { class: 'terms' }, neighbors(row).map(function (p) {
        return el('div', null,
          el('span', { text: p.name + ' — TVL ' + fmtUsd(p.tvl_usd) + ', actual ' + fmtUsd(p.mcap_usd) }),
          el('b', { class: 'num', text: 'model ' + fmtUsd(modelValue(p.tvl_usd)) }));
      }))
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Fitted odds terms' }),
      el('div', { class: 'terms' }, row.odds_terms.map(function (t) {
        return el('div', null, el('span', { text: t.label }), el('b', { class: 'num', text: (t.value >= 0 ? '+' : '') + t.value.toFixed(3) }));
      })),
      el('p', { class: 'sub', text: 'Log-odds contributions: intercept plus each term, passed through the logistic function. Value at launch follows log10(value) = ' + DATA.value_fit.intercept + ' + ' + DATA.value_fit.slope + ' x log10(TVL).' })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Why it ranks here' }),
      el('p', { text: why })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Farm verdict' }),
      el('div', { class: 'econ' },
        el('div', null, el('span', { text: 'Verdict' }), el('b', null, el('span', { class: 'verdict ' + row.farm_verdict.toLowerCase(), text: row.farm_verdict }))),
        el('div', null, el('span', { text: 'Net dollars per hour' }), el('b', { class: 'num', text: '$' + econ.net_usd_per_hour + '/h' })),
        el('div', null, el('span', { text: 'Expected payout (EV x 1e-5)' }), el('b', { class: 'num', text: fmtUsd(econ.expected_payout_usd) })),
        el('div', null, el('span', { text: 'Gas fees over the plan' }), el('b', { class: 'num', text: '$' + econ.fees_usd })),
        el('div', null, el('span', { text: 'Hours over the plan' }), el('b', { class: 'num', text: String(econ.hours) + 'h' }))
      ),
      el('p', { class: 'sub', text: 'Farm at $' + DATA.farm.farm_at + '/h or more, Marginal at $' + DATA.farm.marginal_at + '/h or more, else Skip. The $' + DATA.farm.ticket_usd.toLocaleString('en-US') + ' ticket sizes the plan\'s steps and their gas only; the payout is the expected value times 1e-5 — ' + (DATA.farm.pool_share * 100) + '% of the launch value reaching farmers, shared by ' + DATA.farm.farmers.toLocaleString('en-US') + ' of them — whatever the ticket.' })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Farm plan' }),
      el('ol', { class: 'steps' }, steps.map(function (s) {
        var at = s.indexOf(' Cost: ');
        var action = at >= 0 ? s.slice(0, at) : s;
        var tail = at >= 0 ? s.slice(at + 1) : '';
        return el('li', null, el('b', { text: action }), el('span', { class: 'cost', text: tail }));
      }))
    ));
    if (typeof dialog.showModal === 'function') {
      if (!dialog.open) dialog.showModal();
    } else {
      dialog.setAttribute('open', '');
    }
  }

  function render() {
    app.textContent = '';
    var shell = el('div', { class: 'shell' });
    shell.appendChild(header());
    shell.appendChild(lede());
    shell.appendChild(strip());
    shell.appendChild(controls());
    shell.appendChild(state.scope === 'live' ? liveTable() : boardTable());
    if (state.scope !== 'live') {
      var fp = flaggedPanel();
      if (fp) shell.appendChild(fp);
      shell.appendChild(modelPanel());
    }
    app.appendChild(shell);
    app.setAttribute('aria-busy', 'false');
    if (!dialog.isConnected) app.appendChild(dialog);
    if (state.selected) openDetail(state.selected);
  }

  readHash();
  render();
  window.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && dialog.open) dialog.close();
  });
})();
