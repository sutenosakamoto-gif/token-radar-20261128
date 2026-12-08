// Token Launch Radar — the model (radar-3).
//
// One sealed snapshot of the protocol universe goes in; a ranked board of
// pre-token protocols comes out. Two quantities are fitted from the snapshot's
// own records, never from a hand-kept list of names:
//
//   value  log10(mcap) = intercept + slope x log10(tvl), fitted by OLS on the
//          119 non-CEX protocols that already record a token with a market
//          cap. A pre-token protocol's value at launch is that line read at
//          its own TVL.
//   odds   a logistic regression (IRLS) for "records a token on CoinGecko",
//          fitted on the pattern-A population: the 158 token-bearing
//          protocols against the 342 that record no token at all. The 258
//          protocols that carry a symbol but no CoinGecko id and no market
//          cap are excluded from training entirely — they already have a
//          token somewhere, so counting them as "no launch" would teach the
//          model that large, tokenised protocols are still waiting to launch.
//
// The ranking key is expected value: EV = value at launch x launch odds.
// A separate deterministic class holds the pre-token rows whose project
// family already trades a token (see parentFlagged): they are not ranked,
// except a watchlist row, which the coverage floor keeps on the board with
// a note. Farm economics are stated assumptions, identical in the model,
// the board and the dashboard: a $5,000 ticket that only sizes the farm
// steps, an expected payout of EV x 1e-5 (a 10% pool shared by 10,000
// farmers), per-chain gas, and a hold whose length follows the protocol's
// age. The verdict is the payout net of gas, per hour of farmer time.

/** One protocol of the snapshot: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** Why a snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-3';

/** How many early (below-floor) rows the board carries under the watchlist floor. */
export const EARLY_ROWS = 160;

/** How many live-token protocols the dashboard's Live view carries. */
export const LIVE_ROWS = 24;

/** The farm ticket, in dollars: a step-size and gas-ratio reference only (see farmEconomics). */
export const FARM_TICKET_USD = 5_000;

/** The share of a launch's expected value one farmer expects: 10% of the pool over 10,000 farmers. */
export const FARM_PAYOUT_RATE = 1e-5;

/** A category earns an odds dummy when it covers at least this share of the fit's training rows. */
export const CATEGORY_MIN_SHARE = 0.04;

const DAY_MS = 86_400_000;

/** Round to 4 decimals: the precision the fitted coefficients and odds are published at. */
const r4 = (n: number): number => Math.round(n * 1e4) / 1e4;

/** Round to 2 decimals: the precision money-per-hour figures are published at. */
const r2 = (n: number): number => Math.round(n * 100) / 100;

/** The median of a sample: the middle value, or the mean of the two middle ones. */
function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 === 1 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2;
}

/** The logistic function, with the linear predictor clamped so exp() never overflows. */
const sigmoid = (z: number): number => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));

/**
 * Solve A x = b by Gauss-Jordan elimination with partial pivoting. The systems
 * here are tiny (a value line, a logistic Hessian) and well conditioned once
 * the caller's ridge term is in; a plain solver keeps the program free of any
 * numeric dependency.
 */
function solve(Ain: number[][], bin: number[]): number[] {
  const n = bin.length;
  const m = Ain.map((row, i) => [...row, bin[i]!]);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(m[r]![i]!) > Math.abs(m[piv]![i]!)) piv = r;
    const tmp = m[i]!;
    m[i] = m[piv]!;
    m[piv] = tmp;
    const d = m[i]![i]!;
    for (let j = 0; j <= n; j++) m[i]![j]! /= d;
    for (let r = 0; r < n; r++) {
      if (r === i || m[r]![i] === 0) continue;
      const f = m[r]![i]!;
      for (let j = 0; j <= n; j++) m[r]![j]! -= f * m[i]![j]!;
    }
  }
  return m.map((row) => row[n]!);
}

/** Whole days from a protocol's listing day to the snapshot's day; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

/** Whether a protocol records no token at all: no market cap, no CoinGecko id, no symbol. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Whether a protocol is one the board may rank: pre-token, not an exchange, not a versioned pool. */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && p.category !== 'CEX' && !VERSIONED.test(p.name);
}

/** Order by listing date, then slug: the walk-forward windows' order everywhere in this model. */
const byDateThenSlug = (a: SnapshotProtocol, b: SnapshotProtocol): number =>
  a.listed_at! < b.listed_at! ? -1 : a.listed_at! > b.listed_at! ? 1 : a.slug < b.slug ? -1 : 1;

// ---------------------------------------------------------------- the value model

/** One value peer as a point of the log-log fit. */
interface ValuePoint {
  slug: string;
  x: number; // log10(tvl_usd)
  y: number; // log10(mcap_usd)
  listed_at: string | null;
}

/** An ordinary least squares line through points, by the normal equations. */
function olsLine(pts: ValuePoint[]): { a: number; b: number } {
  const n = pts.length;
  let s01 = 0;
  let s11 = 0;
  let t0 = 0;
  let t1 = 0;
  for (const p of pts) {
    s01 += p.x;
    s11 += p.x * p.x;
    t0 += p.y;
    t1 += p.x * p.y;
  }
  const [a, b] = solve(
    [
      [n, s01],
      [s01, s11],
    ],
    [t0, t1],
  );
  return { a: a!, b: b! };
}

/** Error factors of a residual set in log10 space: RMSE and median absolute error, as x-factors. */
function errorFactors(resid: number[]): { rmse_x: number; mdae_x: number } {
  const rmse = Math.sqrt(resid.reduce((s, v) => s + v * v, 0) / resid.length);
  const mdae = median(resid.map((v) => Math.abs(v)));
  return { rmse_x: Math.round(10 ** rmse * 100) / 100, mdae_x: Math.round(10 ** mdae * 100) / 100 };
}

/** The fitted value model and its held-out scores, all measured on the same 119 peers. */
export interface ValueFit {
  peers: number;
  intercept: number;
  slope: number;
  loo_rmse_x: number;
  loo_mdae_x: number;
  wf_rmse_x: number;
  wf_mdae_x: number;
  /** Dated peers the walk-forward could use, and its train/test split of them. */
  wf_dated: number;
  wf_train: number;
  wf_test: number;
  /** The flat baseline's leave-one-out error: predicting every peer at the median mcap/TVL ratio. */
  flat_x: number;
  /** The interquartile factors of the fit's own residuals: a fitted value's honest range. */
  resid_p25: number;
  resid_p75: number;
}

/**
 * Fit the value line on the token-bearing, non-CEX peers (a peer must record a
 * CoinGecko id and a positive market cap). The published coefficients are the
 * fit rounded to 4 decimals, and every fitted value in the program is read
 * from the rounded line, so the dashboard's arithmetic reproduces the board
 * exactly. Validation (leave-one-out and a date-ordered walk-forward) refits
 * at full precision and never drops a peer from evaluation.
 */
export function fitValue(protocols: SnapshotProtocol[]): ValueFit {
  const peers = protocols.filter((p) => p.gecko_id !== null && p.mcap_usd !== null && p.mcap_usd > 0 && p.category !== 'CEX');
  const pts: ValuePoint[] = peers.map((p) => ({
    slug: p.slug,
    x: Math.log10(p.tvl_usd),
    y: Math.log10(p.mcap_usd!),
    listed_at: p.listed_at,
  }));
  const full = olsLine(pts);
  const intercept = r4(full.a);
  const slope = r4(full.b);

  // Leave-one-out: refit without each peer in turn, score that peer.
  const loo: number[] = [];
  for (let k = 0; k < pts.length; k++) {
    const rest = pts.filter((_, i) => i !== k);
    const f = olsLine(rest);
    loo.push(pts[k]!.y - (f.a + f.b * pts[k]!.x));
  }
  // Walk-forward: the earliest 60% of dated peers train, the rest are scored.
  const dated = pts
    .filter((p) => p.listed_at !== null)
    .sort((u, v) => (u.listed_at! < v.listed_at! ? -1 : u.listed_at! > v.listed_at! ? 1 : u.slug < v.slug ? -1 : 1));
  const cut = Math.floor(dated.length * 0.6);
  const wfTrain = dated.slice(0, cut);
  const wfTest = dated.slice(cut);
  const wfFit = olsLine(wfTrain);
  const wf = wfTest.map((p) => p.y - (wfFit.a + wfFit.b * p.x));
  // The flat baseline under the same leave-one-out: the median log ratio of the rest.
  const flatLoo: number[] = [];
  for (let k = 0; k < pts.length; k++) {
    const rest = pts.filter((_, i) => i !== k);
    const med = median(rest.map((p) => p.y - p.x));
    flatLoo.push(pts[k]!.y - (pts[k]!.x + med));
  }
  const flatRmse = Math.sqrt(flatLoo.reduce((s, v) => s + v * v, 0) / flatLoo.length);
  // Residual factors of the fit, nearest-rank quartiles: how far actual peers
  // land from the line, as x-factors on a fitted value.
  const factors = pts.map((p) => 10 ** (p.y - (full.a + full.b * p.x))).sort((a, b) => a - b);
  const quartile = (q: number): number => factors[Math.min(factors.length - 1, Math.floor(q * factors.length))]!;

  const looM = errorFactors(loo);
  const wfM = errorFactors(wf);
  return {
    peers: pts.length,
    intercept,
    slope,
    loo_rmse_x: looM.rmse_x,
    loo_mdae_x: looM.mdae_x,
    wf_rmse_x: wfM.rmse_x,
    wf_mdae_x: wfM.mdae_x,
    wf_dated: dated.length,
    wf_train: wfTrain.length,
    wf_test: wfTest.length,
    flat_x: Math.round(10 ** flatRmse * 100) / 100,
    resid_p25: quartile(0.25),
    resid_p75: quartile(0.75),
  };
}

/** A protocol's fitted value at launch, in whole dollars, from the shipped line. */
export function fittedValueUsd(p: SnapshotProtocol, fit: ValueFit): number {
  return Math.round(10 ** (fit.intercept + fit.slope * Math.log10(p.tvl_usd)));
}

// ---------------------------------------------------------------- the odds model

/**
 * The category dummies one training set supports: categories covering at
 * least CATEGORY_MIN_SHARE of its rows. Defined from training rows only —
 * in every cross-validation fold and walk-forward window as well as the
 * final fit — so no held-out row can vote for its own features.
 */
function categoriesOf(train: SnapshotProtocol[]): string[] {
  const min = Math.max(1, Math.round(train.length * CATEGORY_MIN_SHARE));
  const counts = new Map<string, number>();
  for (const p of train) counts.set(p.category ?? 'Other', (counts.get(p.category ?? 'Other') ?? 0) + 1);
  return [...counts.entries()]
    .filter(([, n]) => n >= min)
    .map(([c]) => c)
    .sort();
}

/** One protocol's odds features: a constant, its age in years, log10 of its chain count, category dummies. */
function oddsFeatures(p: SnapshotProtocol, asOf: string, categories: string[]): number[] {
  const age = ageDays(asOf, p.listed_at);
  const row = [1, (age ?? 365) / 365, Math.log10(Math.max(1, p.chains.length))];
  for (const c of categories) row.push((p.category ?? 'Other') === c ? 1 : 0);
  return row;
}

/**
 * Logistic regression by iteratively reweighted least squares: Newton steps
 * on the log-likelihood with a 1e-4 ridge for stability, at most 100 rounds,
 * stopped when the largest step is under 1e-9. The returned coefficients are
 * rounded to 4 decimals and the rounded vector is what predicts, so the
 * dashboard can reproduce every odd on the board from the published numbers.
 */
function logitFit(X: number[][], y: number[]): number[] {
  const n = X[0]!.length;
  let beta = new Array<number>(n).fill(0);
  for (let iter = 0; iter < 100; iter++) {
    const a: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    const g: number[] = new Array<number>(n).fill(0);
    for (let k = 0; k < X.length; k++) {
      const row = X[k]!;
      const z = row.reduce((s, v, j) => s + v * beta[j]!, 0);
      const pr = sigmoid(z);
      const w = Math.max(pr * (1 - pr), 1e-6);
      for (let i = 0; i < n; i++) {
        g[i]! += row[i]! * (y[k]! - pr);
        for (let j = 0; j < n; j++) a[i]![j]! += row[i]! * row[j]! * w;
      }
    }
    for (let i = 0; i < n; i++) a[i]![i]! += 1e-4;
    const step = solve(a, g);
    let biggest = 0;
    for (let i = 0; i < n; i++) {
      beta[i]! += step[i]!;
      biggest = Math.max(biggest, Math.abs(step[i]!));
    }
    if (biggest < 1e-9) break;
  }
  return beta.map(r4);
}

const predict = (beta: number[], row: number[]): number => sigmoid(row.reduce((s, v, j) => s + v * beta[j]!, 0));

const brierOf = (preds: number[], y: number[]): number => preds.reduce((s, pr, k) => s + (pr - y[k]!) ** 2, 0) / y.length;
const baseBrierOf = (y: number[]): number => {
  const rate = y.reduce((s, v) => s + v, 0) / y.length;
  return rate * (1 - rate);
};

/** One calibration band of the out-of-fold odds: what was predicted against what happened. */
export interface CalibrationBand {
  band: string;
  n: number;
  mean_pred: number;
  obs_rate: number;
}

/** The fitted odds model and its held-out scores, all measured on the pattern-A population. */
export interface OddsFit {
  beta: number[];
  categories: string[];
  train_rows: number;
  positives: number;
  base_rate: number;
  base_brier: number;
  cv_brier: number;
  cv_bss: number;
  wf_brier: number;
  wf_bss: number;
  wf_train: number;
  wf_test: number;
  calib_err: number;
  calibration: CalibrationBand[];
}

/**
 * Fit the launch odds on the pattern-A population: every protocol except the
 * symbol-only class (a CoinGecko id makes a positive; recording no token at
 * all makes a negative). Validation is leak-free by construction: the
 * 5-fold cross-validation assigns folds by slug-sorted position and the
 * walk-forward trains on the earliest 60% of dated rows, and in each fold
 * and window the category dummies are defined from that fold's training
 * rows only, at the same 4% share the final fit uses.
 */
export function fitOdds(snapshot: Snapshot): OddsFit {
  const rows = [...snapshot.protocols]
    .filter((p) => !(p.gecko_id === null && p.symbol !== null))
    .sort((a, b) => (a.slug < b.slug ? -1 : 1));
  const y = rows.map((p) => (p.gecko_id === null ? 0 : 1));
  const asOf = snapshot.as_of;

  // Cross-validation: out-of-fold predictions for every row.
  const oof = new Array<number>(rows.length).fill(0);
  for (let f = 0; f < 5; f++) {
    const train = rows.filter((_, i) => i % 5 !== f);
    const trainY = train.map((p) => (p.gecko_id === null ? 0 : 1));
    const cats = categoriesOf(train);
    const beta = logitFit(
      train.map((p) => oddsFeatures(p, asOf, cats)),
      trainY,
    );
    rows.forEach((p, i) => {
      if (i % 5 === f) oof[i] = predict(beta, oddsFeatures(p, asOf, cats));
    });
  }
  const cvBrier = brierOf(oof, y);
  const baseBrier = baseBrierOf(y);

  // Walk-forward: dated rows only, earliest 60% train.
  const datedIdx = rows
    .map((p, i) => i)
    .filter((i) => rows[i]!.listed_at !== null)
    .sort((a, b) => byDateThenSlug(rows[a]!, rows[b]!));
  const cut = Math.floor(datedIdx.length * 0.6);
  const trainIdx = datedIdx.slice(0, cut);
  const testIdx = datedIdx.slice(cut);
  const trainRows = trainIdx.map((i) => rows[i]!);
  const wfCats = categoriesOf(trainRows);
  const wfBeta = logitFit(
    trainRows.map((p) => oddsFeatures(p, asOf, wfCats)),
    trainIdx.map((i) => y[i]!),
  );
  const wfPreds = testIdx.map((i) => predict(wfBeta, oddsFeatures(rows[i]!, asOf, wfCats)));
  const wfY = testIdx.map((i) => y[i]!);
  const wfBrier = brierOf(wfPreds, wfY);

  // Calibration of the out-of-fold predictions, in ten probability bands.
  const calibration: CalibrationBand[] = [];
  let calibErr = 0;
  for (let b = 0; b < 10; b++) {
    const lo = b / 10;
    const hi = (b + 1) / 10;
    const idx = rows.map((_, i) => i).filter((i) => oof[i]! >= lo && (b === 9 ? oof[i]! <= hi : oof[i]! < hi));
    if (idx.length === 0) continue;
    const mp = idx.reduce((s, i) => s + oof[i]!, 0) / idx.length;
    const or = idx.reduce((s, i) => s + y[i]!, 0) / idx.length;
    calibErr += idx.length * Math.abs(mp - or);
    calibration.push({ band: `${lo.toFixed(1)}-${hi.toFixed(1)}`, n: idx.length, mean_pred: r4(mp), obs_rate: r4(or) });
  }

  const categories = categoriesOf(rows);
  const beta = logitFit(
    rows.map((p) => oddsFeatures(p, asOf, categories)),
    y,
  );
  return {
    beta,
    categories,
    train_rows: rows.length,
    positives: y.reduce((s, v) => s + v, 0),
    base_rate: r4(y.reduce((s, v) => s + v, 0) / y.length),
    base_brier: r4(baseBrier),
    cv_brier: r4(cvBrier),
    cv_bss: r4(1 - cvBrier / baseBrier),
    wf_brier: r4(wfBrier),
    wf_bss: r4(1 - wfBrier / baseBrierOf(wfY)),
    wf_train: trainIdx.length,
    wf_test: testIdx.length,
    calib_err: r4(calibErr / rows.length),
    calibration,
  };
}

/** A protocol's launch odds under the fitted model, rounded to 4 decimals before any EV is formed from it. */
export function launchOdds(p: SnapshotProtocol, asOf: string, fit: OddsFit): number {
  return r4(predict(fit.beta, oddsFeatures(p, asOf, fit.categories)));
}

// ---------------------------------------------------------------- the parent-token flag

/**
 * Documented stem collisions: pre-token slugs whose first hyphen segment
 * matches a symbol-bearing slug of a DIFFERENT project. nexus-btc's only stem
 * match is nexus-mutual-insurance (symbol NXM) — Nexus Mutual, an insurance
 * protocol, not the Nexus BTC project (verified by hand, 2026-12-04). The
 * exclusion is explicit rather than a tightened rule because a minimum stem
 * length would also drop the genuine okx-xbtc (stem 'okx', length 3), and a
 * two-segment rule would drop binance-bitcoin, gate-sol and the other
 * single-segment families.
 */
export const PARENT_FLAG_COLLISIONS: ReadonlySet<string> = new Set(['nexus-btc']);

/** One row of the parent-token class: a pre-token protocol whose project family already trades a token. */
export interface FlaggedRow {
  slug: string;
  name: string;
  category: string | null;
  tvl_usd: number;
  stem: string;
  matched_slug: string | null;
  matched_symbol: string | null;
  on_watchlist: boolean;
}

/**
 * The parent-token flag, a deterministic rule over the snapshot's own fields:
 * a pre-token protocol is flagged when the first hyphen segment of its slug
 * equals the first hyphen segment of some symbol-bearing protocol's slug —
 * the mark of a second product of a project that already has a token. The
 * flagged rows form their own class and are never ranked as early finds;
 * plume-vaults and usdd are NOT caught by this rule (no symbol-bearing slug
 * shares their stem) and stay ordinary ranked rows with a category note in
 * the dashboard text, never a hardcoded exclusion.
 */
export function parentFlagged(snapshot: Snapshot): FlaggedRow[] {
  const symbolStems = new Set(snapshot.protocols.filter((p) => p.symbol !== null).map((p) => p.slug.split('-')[0]!));
  return snapshot.protocols
    .filter((p) => isPreToken(p) && symbolStems.has(p.slug.split('-')[0]!) && !PARENT_FLAG_COLLISIONS.has(p.slug))
    .map((p) => {
      const stem = p.slug.split('-')[0]!;
      const match = snapshot.protocols.find((q) => q.symbol !== null && q.slug.split('-')[0] === stem && q.slug !== p.slug);
      return {
        slug: p.slug,
        name: p.name,
        category: p.category,
        tvl_usd: p.tvl_usd,
        stem,
        matched_slug: match?.slug ?? null,
        matched_symbol: match?.symbol ?? null,
        on_watchlist: snapshot.watchlist.includes(p.slug),
      };
    })
    .sort((a, b) => (a.slug < b.slug ? -1 : 1));
}

// ---------------------------------------------------------------- farm economics

/** Gas for one transaction, in dollars, by chain: the stated table the dashboard prints. */
const L2_CHAINS: ReadonlySet<string> = new Set([
  'Arbitrum', 'Optimism', 'Base', 'Scroll', 'Linea', 'zkSync Era', 'Mantle', 'Mode', 'Blast',
  'Taiko', 'Unichain', 'Starknet', 'Polygon zkEVM', 'Manta Pacific', 'Fraxtal', 'Zora', 'Metis',
  'Boba', 'World Chain', 'Celo', 'Gnosis', 'Moonbeam',
]);

/** One transaction's gas on a chain: Ethereum $8, other L2s $1, Solana $0.05, BSC/Avalanche $0.50, Polygon $0.10, anything else $2. */
export function gasUsd(chain: string): number {
  if (chain === 'Ethereum') return 8;
  if (chain === 'Solana') return 0.05;
  if (chain === 'Binance' || chain === 'BSC' || chain === 'Avalanche') return 0.5;
  if (chain === 'Polygon') return 0.1;
  if (L2_CHAINS.has(chain)) return 1;
  return 2;
}

/**
 * How long a farm position is held, from the protocol's age: a protocol that
 * has run less than half a year with no token gets the longest qualifying
 * window (90 days), one under a year gets 45, and an older or undated one 30.
 */
export function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 90;
  if (age < 365) return 45;
  return 30;
}

/** A row's farm verdict, from its net dollars per hour: Farm at $10/h, Marginal at $2/h, else Skip. */
export type FarmVerdict = 'Farm' | 'Marginal' | 'Skip';

/** The farm economics of one board row, under the stated assumptions. */
export interface FarmEconomics {
  payout_usd: number;
  fees_usd: number;
  hours: number;
  net_per_hour_usd: number;
  verdict: FarmVerdict;
  hold_days: number;
}

/**
 * The economics of farming one row. The payout is EV x 1e-5 — a 10% launch
 * pool shared by 10,000 farmers — and nothing else: the $5,000 ticket never
 * enters the payout, it only sizes the steps of the plan (how much capital
 * each step deploys, and against which chain's gas the plan is priced).
 * Fees are the plan's own gas: three transactions on the first chain (fund,
 * act, claim), one on the second chain (or the first again), and one weekly
 * qualifying transaction per week of the hold. Time is the plan's own
 * minutes: 70 minutes of setup, action, second-chain work, claiming and
 * logging, plus 10 minutes a week over the hold.
 */
export function farmEconomics(p: SnapshotProtocol, ev: number, age: number | null): FarmEconomics {
  const hold = holdDaysFor(age);
  const weeks = hold / 7;
  const first = p.chains[0] ?? '';
  const second = p.chains.length >= 2 ? p.chains[1]! : first;
  const fees = gasUsd(first) * (3 + weeks) + gasUsd(second);
  const hours = (70 + 10 * weeks) / 60;
  const payout = ev * FARM_PAYOUT_RATE;
  const net = (payout - fees) / hours;
  return {
    payout_usd: r2(payout),
    fees_usd: r2(fees),
    hours: r2(hours),
    net_per_hour_usd: r2(net),
    verdict: net >= 10 ? 'Farm' : net >= 2 ? 'Marginal' : 'Skip',
    hold_days: hold,
  };
}

/** A farm step before it is flattened to a board string: the action, its cost, its time. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** A step as one board string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** The category's core action, in words a farmer can follow. */
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital.toLocaleString('en-US')} of USDC to ${name} on ${chain} and keep the position open`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Provide $${capital.toLocaleString('en-US')} of liquidity to ${name}'s main pool on ${chain} and keep the position open`;
  if (c.includes('bridge')) return `Bridge $${capital.toLocaleString('en-US')} of USDC to ${chain} through ${name} and use the bridged funds in its app`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital.toLocaleString('en-US')} of the chain's staking asset through ${name} and keep the receipt token`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital.toLocaleString('en-US')} of USDC as margin on ${name} and open one small hedged trade`;
  if (c.includes('prediction')) return `Fund $${capital.toLocaleString('en-US')} and take one market position on ${name}`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital.toLocaleString('en-US')} into a ${name} vault on ${chain} and keep the vault shares`;
  if (c.includes('stable')) return `Mint or deposit $${capital.toLocaleString('en-US')} of the stable asset through ${name} on ${chain}`;
  if (c.includes('rwa')) return `Mint $${capital.toLocaleString('en-US')} of the protocol's yield asset on ${chain} and hold it`;
  if (c.includes('insurance')) return `Buy $${capital.toLocaleString('en-US')} of cover from ${name} on ${chain} and keep the policy`;
  return `Deposit $${capital.toLocaleString('en-US')} of USDC into ${name} on ${chain} and keep the position open`;
}

/**
 * A protocol's farm plan: seven steps whose gas and minutes are exactly the
 * ones farmEconomics charges — three transactions on the first chain, one on
 * the second, one qualifying action a week over the hold. The $5,000 ticket
 * is split across the two deployment steps ($3,000 on the first chain,
 * $2,000 on the second, or the whole ticket deepened on a single-chain
 * protocol); it sizes the steps and never enters the payout.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null, econ: FarmEconomics): FarmStep[] {
  const first = p.chains[0] ?? 'its main chain';
  const second = p.chains.length >= 2 ? p.chains[1]! : null;
  const g1 = gasUsd(p.chains[0] ?? '');
  const g2 = gasUsd(second ?? p.chains[0] ?? '');
  const weeks = econ.hold_days / 7;
  const weeklyGas = g1 * weeks;
  const steps: FarmStep[] = [
    {
      text: `Open a fresh wallet that holds only the funds for this farm, keep its seed phrase offline, and fund it with the $${FARM_TICKET_USD.toLocaleString('en-US')} ticket on ${first}`,
      cost: `$${g1.toFixed(2)} of gas on ${first}`,
      time: '20 minutes',
    },
    {
      text: actionFor(p, 3_000, first),
      cost: `$3,000 of the ticket and $${g1.toFixed(2)} of gas on ${first}`,
      time: '15 minutes to set up',
    },
    second !== null
      ? {
          text: `Bridge $2,000 of the ticket to ${second} and repeat the position there, so the farm is active on both of ${p.name}'s main chains`,
          cost: `$2,000 of the ticket and $${g2.toFixed(2)} of gas on ${second}`,
          time: '10 minutes',
        }
      : {
          text: `Deepen the ${first} position with the remaining $2,000 of the ticket, since ${p.name} runs on one chain only`,
          cost: `$2,000 of the ticket and $${g2.toFixed(2)} of gas on ${first}`,
          time: '10 minutes',
        },
    {
      text: `Make one qualifying action every week of the hold — a deposit, a borrow, a swap or a vote — so the wallet appears in every weekly snapshot the protocol takes`,
      cost: `$${weeklyGas.toFixed(2)} of gas on ${first} over the hold ($${g1.toFixed(2)} a week)`,
      time: `10 minutes a week for ${econ.hold_days} days`,
    },
    {
      text: `Hold both positions for the full ${econ.hold_days} days without withdrawing, so the activity spans more than one eligibility window`,
      cost: 'the ticket stays in the positions; no further gas',
      time: `${econ.hold_days} days`,
    },
    {
      text: `When a launch or points conversion is announced, claim only from the link on the protocol's own page or its verified announcement, and never pay a third party to claim`,
      cost: `$${g1.toFixed(2)} of gas on ${first} to claim`,
      time: '15 minutes',
    },
    {
      text: `Write the wallet, the chains, the dates and every transaction hash in a farm log, so the position can be repeated, audited or unwound later`,
      cost: 'nothing but the log',
      time: '10 minutes',
    },
  ];
  return steps;
}

// ---------------------------------------------------------------- the board

/** One row of board.json: a ranked pre-token protocol with its fitted figures and its farm plan. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  value_at_launch_usd: number;
  launch_odds: number;
  implied_value_usd: number;
  range_low_usd: number;
  range_high_usd: number;
  verdict: FarmVerdict;
  farm: FarmEconomics;
  parent_token_note: string | null;
  model: {
    value_intercept: number;
    value_slope: number;
    log10_tvl: number;
  };
  farm_steps: string[];
}

/** The note a flagged watchlist row carries: why it is ranked at all, and how to read its odds. */
function parentNote(f: FlaggedRow): string {
  return (
    `Parent token already trades: this protocol's project family has a token (${f.matched_symbol ?? 'see ' + (f.matched_slug ?? f.stem)}), ` +
    `so it sits in the parent-token class and would not be ranked on its own. It stays on the board only because the watchlist floor ` +
    `requires every watchlist slug; read its launch odds as the chance of a further token for this product, not of a first launch.`
  );
}

/**
 * The ranked board: every watchlist slug (the floor, kept even when the
 * parent-token rule flags it), then the strongest early rows — rankable,
 * below the floor, not flagged — by expected value, capped at EARLY_ROWS.
 * Rows are ranked by EV descending, ties broken by slug, and a row's EV is
 * formed from the published (rounded) fitted value and odds, so the board
 * can be recomputed by hand from the dashboard's own figures.
 */
export function buildBoard(snapshot: Snapshot, valueFit: ValueFit, oddsFit: OddsFit): BoardRow[] {
  const index = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const flagged = parentFlagged(snapshot);
  const flaggedBySlug = new Map(flagged.map((f) => [f.slug, f]));
  const chosen = new Map<string, SnapshotProtocol>();
  for (const slug of snapshot.watchlist) {
    const p = index.get(slug);
    if (p !== undefined) chosen.set(slug, p);
  }
  const score = (p: SnapshotProtocol): { value: number; odds: number; ev: number } => {
    const value = fittedValueUsd(p, valueFit);
    const odds = launchOdds(p, snapshot.as_of, oddsFit);
    return { value, odds, ev: Math.round(value * odds) };
  };
  const early = snapshot.protocols
    .filter((p) => !chosen.has(p.slug) && isRankable(p) && p.tvl_usd < snapshot.floor_usd && !flaggedBySlug.has(p.slug))
    .map((p) => ({ p, ev: score(p).ev }))
    .sort((a, b) => b.ev - a.ev || (a.p.slug < b.p.slug ? -1 : 1))
    .slice(0, EARLY_ROWS);
  for (const e of early) chosen.set(e.p.slug, e.p);

  const scored = [...chosen.values()].map((p) => {
    const { value, odds, ev } = score(p);
    const age = ageDays(snapshot.as_of, p.listed_at);
    const econ = farmEconomics(p, ev, age);
    return { p, value, odds, ev, age, econ };
  });
  scored.sort((a, b) => b.ev - a.ev || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  return scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token' as const,
    age_days: s.age,
    value_at_launch_usd: s.value,
    launch_odds: s.odds,
    implied_value_usd: s.ev,
    range_low_usd: Math.round(s.ev * valueFit.resid_p25),
    range_high_usd: Math.round(s.ev * valueFit.resid_p75),
    verdict: s.econ.verdict,
    farm: s.econ,
    parent_token_note: flaggedBySlug.has(s.p.slug) ? parentNote(flaggedBySlug.get(s.p.slug)!) : null,
    model: {
      value_intercept: valueFit.intercept,
      value_slope: valueFit.slope,
      log10_tvl: r4(Math.log10(s.p.tvl_usd)),
    },
    farm_steps: farmSteps(s.p, s.age, s.econ).map(stepText),
  }));
}

/** A live-token protocol for the dashboard's Live view: it already trades, so the market's value stands, not a model's. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

/** The live-token protocols, by market cap: the board's separate comparison set, never ranked. */
export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
    }));
}

/** One value peer for the dashboard's detail view: its actual market cap beside the model's fitted value. */
export interface PeerRow {
  slug: string;
  name: string;
  tvl_usd: number;
  mcap_usd: number;
  fitted_usd: number;
}

/** A board row's compact form for data.js: everything the page renders, farm plan included. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  value_at_launch_usd: number;
  launch_odds: number;
  implied_value_usd: number;
  range_low_usd: number;
  range_high_usd: number;
  verdict: FarmVerdict;
  payout_usd: number;
  fees_usd: number;
  hours: number;
  net_per_hour_usd: number;
  parent_token_note: string | null;
  farm_steps: string[];
}

/** Everything the dashboard renders: the board, the live set, the flagged class, the fits and the counts. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  flagged_size: number;
  counts: {
    protocols: number;
    pre_token: number;
    symbol_only: number;
    token_bearing: number;
  };
  value: ValueFit;
  odds: OddsFit;
  board_checksum: string;
  rows: RadarRow[];
  live: LiveRow[];
  flagged: FlaggedRow[];
  peers: PeerRow[];
}

/** A 32-bit FNV-1a checksum of the board's slug:value lines: the integrity strip's fingerprint. */
export function boardChecksum(board: BoardRow[]): string {
  let h = 0x811c9dc5;
  const text = board.map((r) => `${r.slug}:${r.implied_value_usd}`).join('|');
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

/** Fit both models and build everything the program writes, from the snapshot alone. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const valueFit = fitValue(snapshot.protocols);
  const oddsFit = fitOdds(snapshot);
  const board = buildBoard(snapshot, valueFit, oddsFit);
  const live = liveRows(snapshot);
  const flagged = parentFlagged(snapshot);
  const peers: PeerRow[] = snapshot.protocols
    .filter((p) => p.gecko_id !== null && p.mcap_usd !== null && p.mcap_usd > 0 && p.category !== 'CEX')
    .map((p) => ({ slug: p.slug, name: p.name, tvl_usd: p.tvl_usd, mcap_usd: p.mcap_usd!, fitted_usd: fittedValueUsd(p, valueFit) }));
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: board.filter((r) => !snapshot.watchlist.includes(r.slug)).length,
    live_size: live.length,
    flagged_size: flagged.length,
    counts: {
      protocols: snapshot.protocols.length,
      pre_token: snapshot.protocols.filter(isPreToken).length,
      symbol_only: snapshot.protocols.filter((p) => p.gecko_id === null && p.symbol !== null).length,
      token_bearing: snapshot.protocols.filter((p) => p.gecko_id !== null).length,
    },
    value: valueFit,
    odds: oddsFit,
    board_checksum: boardChecksum(board),
    rows: board.map((r) => ({
      rank: r.rank,
      slug: r.slug,
      name: r.name,
      category: r.category,
      chains: r.chains,
      tvl_usd: r.tvl_usd,
      change_7d: r.change_7d,
      listed_at: r.listed_at,
      age_days: r.age_days,
      value_at_launch_usd: r.value_at_launch_usd,
      launch_odds: r.launch_odds,
      implied_value_usd: r.implied_value_usd,
      range_low_usd: r.range_low_usd,
      range_high_usd: r.range_high_usd,
      verdict: r.verdict,
      payout_usd: r.farm.payout_usd,
      fees_usd: r.farm.fees_usd,
      hours: r.farm.hours,
      net_per_hour_usd: r.farm.net_per_hour_usd,
      parent_token_note: r.parent_token_note,
      farm_steps: r.farm_steps,
    })),
    live,
    flagged,
    peers,
  };
  return { board, radar };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `the board holds ${board.length} rows`;
  const slugs = new Set(board.map((r) => r.slug));
  if (slugs.size !== board.length) return 'the board repeats a slug';
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.trim().length < 20 || s.trim().length > 600) return `${r.slug} has a farm step of ${s.trim().length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
