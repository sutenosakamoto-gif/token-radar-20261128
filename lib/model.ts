// Token Radar's model, radar-3: fitted from the snapshot's own peer record.
//
// The board covers every slug in the snapshot's watchlist (the floor, never a ceiling)
// and adds pre-token protocols below the watchlist floor: the early rows the radar
// exists to find. A protocol records no token when its entry carries no market cap,
// no CoinGecko id and no symbol; the snapshot's live-token protocols are kept apart
// and shown with the market's own values, never mixed into the ranked board.
//
// Two components, fitted separately on the snapshot itself, at run time:
//
//   value at launch: log10(mcap) = A + B x log10(tvl), ordinary least squares over
//     the token-bearing peers that record a market cap and are not exchanges.
//     Growth, age, chain count and category were tested and dropped: none of them
//     improved both the leave-one-out error and the walk-forward error, so the
//     fitted value is a power law in TVL alone. A TVL quadratic term, a one-bit
//     pass-through-asset dummy and a train-side-only dust exclusion were tested
//     the same way in radar-3 and also dropped (each failed at least one of the
//     four held-out numbers: LOO and walk-forward, RMSE and median absolute
//     error). The walk-forward test trains on the earliest 60% of dated peers
//     by listing date and tests on the rest.
//   launch odds: a logistic fit of "records a token with a CoinGecko id" on
//     age in years, log10(chain count) and a dummy per category with at least
//     4% of the training rows. The training rows are the 500 protocols that
//     settle the question: the 158 that record a token and the 342 that record
//     no token at all. The 258 protocols that carry a symbol but no CoinGecko
//     id and no market cap are neither: radar-2 trained them as no-token rows,
//     which contradicted this file's own isPreToken definition, so radar-3
//     excludes them from the fit entirely. On these clean labels TVL (raw and
//     category-relative), an age-squared term and a multi-chain flag were each
//     re-tested and dropped: none improved both held-out Brier skill scores.
//     Validation is leak-free: in every cross-validation fold and in the
//     walk-forward window, the category dummy set is defined from that fold's
//     or window's training rows only, at the same 4% threshold. (An earlier
//     design defined the dummies on all rows; measured on the rejected
//     symbol-relabel variant, that alone inflated the walk-forward skill
//     score from 3.3% to 7.3%.)
//
//   expected value = fitted value x fitted odds, and that is the ranking key.
//   P25-P75 is the expected value times the fitted value residuals' 25th and 75th
//   percentiles, so the range is the peer dispersion itself.
//
// One more class is kept apart from the ranking: pre-token protocols whose slug
// stem matches the stem of a symbol-bearing protocol are flagged as likely
// sub-protocols of a project whose token already exists (see parentFlagged);
// they are shown as their own class, not ranked, unless the watchlist carries
// them, in which case the gate's coverage rule keeps them on the board with
// the flag shown.
//
// No protocol name is ever special-cased in scoring: the same functions score
// every row. The single named exception is the documented stem-collision
// exclusion in PARENT_FLAG_COLLISIONS, which changes no score.

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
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

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-3';

/** How many pre-token protocols below the watchlist floor the early radar carries. */
export const EARLY_ROWS = 160;

/** How many live-token protocols the Live token view carries, by market cap. */
export const LIVE_ROWS = 24;

/**
 * The farm ticket every plan is quoted at, in dollars. The ticket sizes the
 * plan's steps (how the money is split between the main and second actions)
 * and the gas they burn; it is NOT an input to the payout, which is the
 * expected value times DROP_POOL_SHARE / FARMERS (= EV x 1e-5) however large
 * the ticket is.
 */
export const FARM_TICKET_USD = 5_000;
/** The share of a launch's value assumed to reach farmers as a pool. */
export const DROP_POOL_SHARE = 0.1;
/** The farmers assumed to share that pool. */
export const FARMERS = 10_000;
/** Net dollars per hour at or above which a plan is a Farm; at or above the lower, Marginal. */
export const VERDICT_FARM_USD_PER_HOUR = 10;
export const VERDICT_MARGINAL_USD_PER_HOUR = 2;

const DAY_MS = 86_400_000;
const UNKNOWN_AGE_DAYS = 365;

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** Whether a protocol is one the board may rank: pre-token, not an exchange, not a versioned pool. */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && p.category !== 'CEX' && !VERSIONED.test(p.name);
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const round2 = (n: number): number => Math.round(n * 100) / 100;

/** Solve a small dense linear system by Gauss-Jordan with partial pivoting. */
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

/** Invert a small dense matrix by Gauss-Jordan with partial pivoting. */
function invert(Ain: number[][]): number[][] {
  const n = Ain.length;
  const m = Ain.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(m[r]![i]!) > Math.abs(m[piv]![i]!)) piv = r;
    const tmp = m[i]!;
    m[i] = m[piv]!;
    m[piv] = tmp;
    const d = m[i]![i]!;
    for (let j = 0; j < 2 * n; j++) m[i]![j]! /= d;
    for (let r = 0; r < n; r++) {
      if (r === i || m[r]![i] === 0) continue;
      const f = m[r]![i]!;
      for (let j = 0; j < 2 * n; j++) m[r]![j]! -= f * m[i]![j]!;
    }
  }
  return m.map((row) => row.slice(n));
}

/** Ordinary least squares for X (rows of features) against y; a small ridge keeps it stable. */
function ols(X: number[][], y: number[]): number[] {
  const n = X[0]!.length;
  const xtx: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => X.reduce((s, row) => s + row[i]! * row[j]!, 0) + (i === j ? 1e-9 : 0)),
  );
  const xty = Array.from({ length: n }, (_, i) => X.reduce((s, row, k) => s + row[i]! * y[k]!, 0));
  return solve(xtx, xty);
}

/** The fitted value model and its held-out errors, in times (10 to the log10 error). */
export interface ValueFit {
  intercept: number;
  slope: number;
  peers: number;
  /** Exact leave-one-out error (RMSE of the log10 residuals), as a times factor. */
  loo_x: number;
  /** Exact leave-one-out median absolute error, as a times factor. */
  loo_mdae_x: number;
  /** Walk-forward error (train earliest 60% by listing date, test the rest), as a times factor. */
  walkforward_x: number;
  /** Walk-forward median absolute error, as a times factor. */
  walkforward_mdae_x: number;
  /** How many peers carry a listing date and so enter the walk-forward split at all. */
  wf_dated: number;
  /** Walk-forward train and test sizes. */
  wf_train: number;
  wf_test: number;
  /** The flat median-ratio baseline's leave-one-out error, as a times factor. */
  flat_x: number;
  /** The fitted residuals' 25th and 75th percentiles, as times factors on the value. */
  p25_factor: number;
  p75_factor: number;
}

/** Fit log10(mcap) = a + b x log10(tvl) on the token-bearing peers that record a market cap. */
export function fitValue(peers: SnapshotProtocol[]): ValueFit {
  const X = peers.map((p) => [1, Math.log10(p.tvl_usd)]);
  const y = peers.map((p) => Math.log10(p.mcap_usd!));
  const [a, b] = ols(X, y);
  const n = X.length;
  const xtx = [
    [n, X.reduce((s, r) => s + r[1]!, 0)],
    [X.reduce((s, r) => s + r[1]!, 0), X.reduce((s, r) => s + r[1]! * r[1]!, 0)],
  ];
  const inv = invert(xtx);
  const fitted = X.map((row) => a! + b! * row[1]!);
  const resid = y.map((v, k) => v - fitted[k]!);
  // Exact leave-one-out through the hat diagonal.
  let looSe = 0;
  const looResid: number[] = [];
  for (let k = 0; k < n; k++) {
    const x = X[k]!;
    const h = x[0]! * (inv[0]![0]! * x[0]! + inv[0]![1]! * x[1]!) + x[1]! * (inv[1]![0]! * x[0]! + inv[1]![1]! * x[1]!);
    const r = resid[k]! / Math.max(1 - h, 0.001);
    looResid.push(r);
    looSe += r * r;
  }
  const looRmse = Math.sqrt(looSe / n);
  const medianAbs = (rs: number[]): number => {
    const s = rs.map((v) => Math.abs(v)).sort((u, v) => u - v);
    return s.length % 2 === 1 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2;
  };
  // Flat baseline: the median mcap/TVL ratio, leave-one-out the same way.
  const logs = peers.map((p) => Math.log10(p.mcap_usd! / p.tvl_usd));
  let flatSe = 0;
  for (let k = 0; k < n; k++) {
    const rest = logs.filter((_, i) => i !== k).sort((u, v) => u - v);
    const med = rest.length % 2 === 1 ? rest[(rest.length - 1) / 2]! : (rest[rest.length / 2 - 1]! + rest[rest.length / 2]!) / 2;
    const r = Math.log10(peers[k]!.mcap_usd!) - Math.log10(peers[k]!.tvl_usd) - med;
    flatSe += r * r;
  }
  const flatRmse = Math.sqrt(flatSe / n);
  // Walk-forward: earliest 60% by listing date train, the rest test.
  const dated = peers.filter((p) => p.listed_at !== null).sort((u, v) => (u.listed_at! < v.listed_at! ? -1 : u.listed_at! > v.listed_at! ? 1 : u.slug < v.slug ? -1 : 1));
  const cut = Math.floor(dated.length * 0.6);
  const tr = dated.slice(0, cut);
  const te = dated.slice(cut);
  const [ta, tb] = ols(
    tr.map((p) => [1, Math.log10(p.tvl_usd)]),
    tr.map((p) => Math.log10(p.mcap_usd!)),
  );
  let wfSe = 0;
  const wfResid: number[] = [];
  for (const p of te) {
    const r = Math.log10(p.mcap_usd!) - (ta! + tb! * Math.log10(p.tvl_usd));
    wfResid.push(r);
    wfSe += r * r;
  }
  const wfRmse = Math.sqrt(wfSe / te.length);
  // Residual quantiles, nearest rank.
  const sorted = [...resid].sort((u, v) => u - v);
  const q = (f: number): number => sorted[Math.min(n - 1, Math.floor(f * n))]!;
  return {
    intercept: round4(a!),
    slope: round4(b!),
    peers: n,
    loo_x: round2(10 ** looRmse),
    loo_mdae_x: round2(10 ** medianAbs(looResid)),
    walkforward_x: round2(10 ** wfRmse),
    walkforward_mdae_x: round2(10 ** medianAbs(wfResid)),
    wf_dated: dated.length,
    wf_train: tr.length,
    wf_test: te.length,
    flat_x: round2(10 ** flatRmse),
    p25_factor: round4(10 ** q(0.25)),
    p75_factor: round4(10 ** q(0.75)),
  };
}

/** One protocol's fitted value at launch, from the value fit. */
export function fittedValue(p: SnapshotProtocol, fit: ValueFit): number {
  return Math.max(1, Math.round(10 ** (fit.intercept + fit.slope * Math.log10(p.tvl_usd))));
}

/** One calibration band: out-of-fold predicted odds against the rate that came true. */
export interface CalibrationBand {
  band: string;
  n: number;
  mean_pred: number;
  obs_rate: number;
}

/** The fitted odds model and its held-out Brier scores. */
export interface OddsFit {
  /** [intercept, age_years, log10_chains, ...category dummies in `categories` order]. */
  beta: number[];
  categories: string[];
  /** How many protocols the fit trains on: token-bearing plus true pre-token. */
  train_rows: number;
  /** How many symbol-only protocols were excluded from training as neither class. */
  excluded_rows: number;
  /** 5-fold cross-validated Brier score. */
  cv_brier: number;
  /** 5-fold Brier skill score against the base rate (1 - cv_brier / base_brier). */
  cv_bss: number;
  /** Walk-forward Brier score (train earliest 60% by listing date, test the rest). */
  walkforward_brier: number;
  /** Walk-forward Brier skill score against the test window's own base rate. */
  walkforward_bss: number;
  /** Walk-forward train and test sizes (dated training rows only). */
  wf_train: number;
  wf_test: number;
  /** The base-rate Brier score (always predicting the overall token rate). */
  base_brier: number;
  base_rate: number;
  /** Out-of-fold calibration, ten bands of predicted odds. */
  calibration: CalibrationBand[];
}

/**
 * A category gets its own odds dummy when at least this share of the rows in
 * question carry it; the rest pool to zero. The share (not a fixed count) is
 * what lets a cross-validation fold or a walk-forward window apply the same
 * rule as the full fit without borrowing the test rows' counts.
 */
const CATEGORY_MIN_SHARE = 0.04;

/** The category dummy set of a row set, under the proportional threshold. */
function categoriesOf(rows: SnapshotProtocol[]): string[] {
  const min = Math.max(1, Math.round(rows.length * CATEGORY_MIN_SHARE));
  const counts = new Map<string, number>();
  for (const p of rows) counts.set(p.category ?? 'Other', (counts.get(p.category ?? 'Other') ?? 0) + 1);
  return [...counts.entries()]
    .filter(([, n]) => n >= min)
    .map(([c]) => c)
    .sort();
}

/** The odds features of one protocol: [1, age in years, log10(chain count), category dummies]. */
function oddsFeatures(p: SnapshotProtocol, asOf: string, categories: string[]): number[] {
  const age = ageDays(asOf, p.listed_at);
  const ageYears = (age ?? UNKNOWN_AGE_DAYS) / 365;
  const chains = Math.log10(Math.max(1, p.chains.length));
  const row = [1, ageYears, chains];
  for (const c of categories) row.push((p.category ?? 'Other') === c ? 1 : 0);
  return row;
}

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));

/** Logistic regression by iteratively reweighted least squares; deterministic, capped iterations. */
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
  return beta.map(round4);
}

function brier(beta: number[], X: number[][], y: number[]): number {
  let se = 0;
  for (let k = 0; k < X.length; k++) {
    const z = X[k]!.reduce((s, v, j) => s + v * beta[j]!, 0);
    const pr = sigmoid(z);
    se += (pr - y[k]!) ** 2;
  }
  return se / X.length;
}

/**
 * The odds training rows: every protocol that settles the question the fit
 * asks. A protocol is a positive when it records a token (a CoinGecko id) and
 * a negative when it records no token at all (isPreToken). A protocol that
 * carries a symbol but no CoinGecko id and no market cap is neither — it
 * plainly has a token the snapshot cannot price — so it is excluded from
 * training rather than counted as a negative, which is what radar-2 did.
 */
export function oddsTrainRows(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols
    .filter((p) => p.gecko_id !== null || isPreToken(p))
    .sort((a, b) => (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
}

const tokenLabel = (p: SnapshotProtocol): number => (p.gecko_id === null ? 0 : 1);

/** Fit the launch-odds logistic model on the training rows and validate it twice, leak-free. */
export function fitOdds(snapshot: Snapshot): OddsFit {
  const rows = oddsTrainRows(snapshot);
  const y = rows.map(tokenLabel);
  const categories = categoriesOf(rows);
  const beta = logitFit(
    rows.map((p) => oddsFeatures(p, snapshot.as_of, categories)),
    y,
  );
  const baseRate = y.reduce((s, v) => s + v, 0) / y.length;
  const baseBrier = baseRate * (1 - baseRate);
  // 5-fold cross-validation, folds by position in the slug-sorted training
  // array. Each fold's category dummy set is defined from that fold's
  // training rows only, so no test row's category count reaches its own fit.
  const oof = new Array<number>(rows.length).fill(0);
  let cvSe = 0;
  for (let f = 0; f < 5; f++) {
    const trIdx = rows.map((_, i) => i).filter((i) => i % 5 !== f);
    const teIdx = rows.map((_, i) => i).filter((i) => i % 5 === f);
    const cats = categoriesOf(trIdx.map((i) => rows[i]!));
    const b = logitFit(
      trIdx.map((i) => oddsFeatures(rows[i]!, snapshot.as_of, cats)),
      trIdx.map((i) => y[i]!),
    );
    for (const i of teIdx) {
      const x = oddsFeatures(rows[i]!, snapshot.as_of, cats);
      const pr = sigmoid(x.reduce((s, v, j) => s + v * b[j]!, 0));
      oof[i] = pr;
      cvSe += (pr - y[i]!) ** 2;
    }
  }
  const cvBrier = cvSe / rows.length;
  // Calibration of the out-of-fold predictions, in ten bands.
  const calibration: CalibrationBand[] = [];
  for (let b = 0; b < 10; b++) {
    const lo = b / 10;
    const hi = (b + 1) / 10;
    const idx = rows.map((_, i) => i).filter((i) => oof[i]! >= lo && (b === 9 ? oof[i]! <= hi : oof[i]! < hi));
    if (idx.length === 0) continue;
    calibration.push({
      band: `${lo.toFixed(1)}-${hi.toFixed(1)}`,
      n: idx.length,
      mean_pred: round4(idx.reduce((s, i) => s + oof[i]!, 0) / idx.length),
      obs_rate: round4(idx.reduce((s, i) => s + y[i]!, 0) / idx.length),
    });
  }
  // Walk-forward: earliest 60% of the dated training rows train, the rest
  // test, with the dummy set defined from the train window only.
  const dated = rows
    .filter((p) => p.listed_at !== null)
    .sort((u, v) => (u.listed_at! < v.listed_at! ? -1 : u.listed_at! > v.listed_at! ? 1 : u.slug < v.slug ? -1 : 1));
  const cut = Math.floor(dated.length * 0.6);
  const tr = dated.slice(0, cut);
  const te = dated.slice(cut);
  const wfCats = categoriesOf(tr);
  const wb = logitFit(
    tr.map((p) => oddsFeatures(p, snapshot.as_of, wfCats)),
    tr.map(tokenLabel),
  );
  const wfBrier = brier(
    wb,
    te.map((p) => oddsFeatures(p, snapshot.as_of, wfCats)),
    te.map(tokenLabel),
  );
  const wfRate = te.reduce((s, p) => s + tokenLabel(p), 0) / te.length;
  const wfBase = wfRate * (1 - wfRate);
  return {
    beta,
    categories,
    train_rows: rows.length,
    excluded_rows: snapshot.protocols.length - rows.length,
    cv_brier: round4(cvBrier),
    cv_bss: round4(1 - cvBrier / baseBrier),
    walkforward_brier: round4(wfBrier),
    walkforward_bss: round4(1 - wfBrier / wfBase),
    wf_train: tr.length,
    wf_test: te.length,
    base_brier: round4(baseBrier),
    base_rate: round4(baseRate),
    calibration,
  };
}

/** One protocol's fitted launch odds, from the odds fit. */
export function fittedOdds(p: SnapshotProtocol, asOf: string, fit: OddsFit): number {
  const x = oddsFeatures(p, asOf, fit.categories);
  const z = x.reduce((s, v, j) => s + v * fit.beta[j]!, 0);
  return sigmoid(z);
}

/** The fitted terms behind one row's odds, for the detail view. */
export function oddsTerms(p: SnapshotProtocol, asOf: string, fit: OddsFit): { label: string; value: number }[] {
  const age = ageDays(asOf, p.listed_at);
  const terms = [
    { label: 'Intercept', value: fit.beta[0]! },
    { label: `Age ${(age ?? UNKNOWN_AGE_DAYS) / 365 >= 1 ? `${round2((age ?? UNKNOWN_AGE_DAYS) / 365)}y` : `${age ?? UNKNOWN_AGE_DAYS}d`} x ${fit.beta[1]!}`, value: fit.beta[1]! * ((age ?? UNKNOWN_AGE_DAYS) / 365) },
    { label: `Chains ${p.chains.length} (log10 ${round2(Math.log10(Math.max(1, p.chains.length)))}) x ${fit.beta[2]!}`, value: fit.beta[2]! * Math.log10(Math.max(1, p.chains.length)) },
  ];
  const cat = p.category ?? 'Other';
  const at = fit.categories.indexOf(cat);
  if (at >= 0) terms.push({ label: `Category ${cat} x ${fit.beta[3 + at]!}`, value: fit.beta[3 + at]! });
  return terms;
}

/** A pre-token protocol whose slug stem matches a token-bearing project's stem. */
export interface ParentFlagRow {
  slug: string;
  name: string;
  category: string | null;
  tvl_usd: number;
  /** The shared first hyphen segment of the slug. */
  stem: string;
  /** The symbol-bearing protocol the stem matched. */
  matched_slug: string;
  matched_symbol: string;
  on_watchlist: boolean;
}

/**
 * Slugs the stem rule flags but a hand audit showed to be a different project
 * that happens to share a first slug segment. The rule itself stays
 * mechanical; this list is the audit trail, and it changes no score.
 * - nexus-btc: its only stem match is nexus-mutual-insurance (NXM), Nexus
 *   Mutual, an insurance protocol — a different project from Nexus BTC
 *   (verified against the snapshot, 2026-12-04). A purely mechanical
 *   tightening was rejected instead: a minimum stem length would also drop
 *   the genuine okx-xbtc (stem 'okx', three letters), and a two-segment rule
 *   would drop binance-bitcoin, gate-sol and the other one-segment families.
 */
const PARENT_FLAG_COLLISIONS: ReadonlySet<string> = new Set(['nexus-btc']);

/**
 * The parent-token flag: a pre-token protocol is flagged when the first
 * hyphen segment of its slug equals the first hyphen segment of some
 * symbol-bearing protocol's slug — the mark of a sub-protocol (a bridge, a
 * staking route, a vault) of a project whose token already exists, so a
 * separate launch of its own is not the base case. Deterministic: the same
 * snapshot always flags the same rows.
 */
export function parentFlagged(snapshot: Snapshot): ParentFlagRow[] {
  const byStem = new Map<string, SnapshotProtocol>();
  for (const p of snapshot.protocols) {
    if (p.symbol === null) continue;
    const stem = p.slug.split('-')[0]!;
    if (!byStem.has(stem)) byStem.set(stem, p);
  }
  return snapshot.protocols
    .filter((p) => isPreToken(p) && !PARENT_FLAG_COLLISIONS.has(p.slug))
    .filter((p) => byStem.has(p.slug.split('-')[0]!))
    .map((p) => {
      const stem = p.slug.split('-')[0]!;
      const match = byStem.get(stem)!;
      return {
        slug: p.slug,
        name: p.name,
        category: p.category,
        tvl_usd: p.tvl_usd,
        stem,
        matched_slug: match.slug,
        matched_symbol: match.symbol!,
        on_watchlist: snapshot.watchlist.includes(p.slug),
      };
    })
    .sort((a, b) => b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1));
}

/** The note a flagged board row carries (only watchlist rows can be both). */
function parentNote(flag: ParentFlagRow): string {
  return `Parent token already exists: this slug's stem matches ${flag.matched_slug} [${flag.matched_symbol}], so the radar treats a separate launch as unlikely; it is on the board only because the watchlist carries it.`;
}

/** A farm step: the action, what it costs, and how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
  /** Numeric cost in dollars, for the economics. */
  cost_usd: number;
  /** Numeric time in minutes (per week when `per_week`); for the economics. */
  minutes: number;
  per_week: boolean;
}

/** A farm verdict and its economics at the stated ticket. */
export interface FarmEconomics {
  verdict: 'Farm' | 'Marginal' | 'Skip';
  expected_payout_usd: number;
  fees_usd: number;
  hours: number;
  net_usd_per_hour: number;
}

/** Typical gas for one transaction on a chain, in dollars. */
function gasFor(chain: string): number {
  const c = chain.toLowerCase();
  if (c.includes('ethereum')) return 8;
  if (c.includes('solana')) return 0.05;
  if (c.includes('polygon')) return 0.1;
  if (c.includes('bsc') || c.includes('bnb') || c.includes('avalanche')) return 0.5;
  if (c.includes('base') || c.includes('arbitrum') || c.includes('optimism') || c.includes('blast') || c.includes('linea') || c.includes('scroll') || c.includes('zksync')) return 1;
  return 2;
}

/** The first chain a protocol names, or a neutral phrase. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** How much of the ticket the main action takes, and how much the second action takes, by TVL tier. */
function deploySplit(p: SnapshotProtocol): { main: number; second: number } {
  if (p.tvl_usd >= 5_000_000_000) return { main: 5000, second: 0 };
  if (p.tvl_usd >= 1_000_000_000) return { main: 3000, second: 2000 };
  if (p.tvl_usd >= 100_000_000) return { main: 2500, second: 2500 };
  return { main: 2500, second: 2500 };
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** The category's main action, second action and weekly action, in the words a farmer can follow. */
function actionsFor(p: SnapshotProtocol, main: number, second: number, chain: string): { main: string; second: string; weekly: string } {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  const m = `$${main}`;
  const s = `$${second}`;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) {
    return {
      main: `Supply ${m} of USDC to ${name} on ${chain} and keep the position open.`,
      second: second > 0 ? `Borrow ${s} of USDC against the supply and hold it in the wallet, so the position shows both sides.` : `Borrow $1,000 of USDC against the supply and hold it in the wallet, so the position shows both sides.`,
      weekly: 'a supply top-up, a borrow adjustment or a repayment',
    };
  }
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) {
    return {
      main: `Provide ${m} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`,
      second: second > 0 ? `Swap ${s} through ${name}'s own router so the wallet shows trading volume as well as liquidity.` : `Swap $1,000 through ${name}'s own router so the wallet shows trading volume as well as liquidity.`,
      weekly: 'a swap through the pool or a liquidity adjustment',
    };
  }
  if (c.includes('bridge')) {
    return {
      main: `Bridge ${m} of USDC to ${chain} through ${name} and use the bridged funds in its app.`,
      second: second > 0 ? `Bridge ${s} back through ${name} a week later, so the wallet shows two-way volume.` : `Bridge $1,000 back through ${name} a week later, so the wallet shows two-way volume.`,
      weekly: 'a small bridge in either direction',
    };
  }
  if (c.includes('staking') || c.includes('restak')) {
    return {
      main: `Stake ${m} of the chain's staking asset through ${name} and keep the receipt token.`,
      second: second > 0 ? `Restake ${s} of the receipt token through ${name}'s restaking route on ${chain}.` : `Delegate a second $1,000 stake to a different validator through ${name}.`,
      weekly: 'a stake top-up or a validator change',
    };
  }
  if (c.includes('perpetual') || c.includes('derivative')) {
    return {
      main: `Deposit ${m} of USDC as margin on ${name} and open one small hedge on ${chain}.`,
      second: second > 0 ? `Keep ${s} of the ticket in reserve as margin and add it only if the position moves against you.` : `Keep $1,000 of the ticket in reserve as margin and add it only if the position moves against you.`,
      weekly: 'a small hedge or a margin adjustment',
    };
  }
  if (c.includes('prediction')) {
    return {
      main: `Fund ${m} and place one market position on ${name} on ${chain}.`,
      second: second > 0 ? `Place a second ${s} position on the opposite side of a different market, so the wallet shows activity in two markets.` : `Place a second $1,000 position on a different market on ${name}.`,
      weekly: 'one market position',
    };
  }
  if (c.includes('curator') || c.includes('allocator') || c.includes('risk')) {
    return {
      main: `Deposit ${m} into a ${name} vault on ${chain} and keep the shares.`,
      second: second > 0 ? `Deposit ${s} into a second ${name} vault with a different strategy on ${chain}.` : `Deposit $1,000 into a second ${name} vault with a different strategy on ${chain}.`,
      weekly: 'a vault deposit or a rebalance',
    };
  }
  if (c.includes('stable')) {
    return {
      main: `Mint or deposit ${m} of the stable asset through ${name} on ${chain}.`,
      second: second > 0 ? `Hold ${s} of the minted asset in a second wallet action, such as a transfer to the protocol's savings route.` : `Hold $1,000 of the minted asset in the protocol's savings route.`,
      weekly: 'a mint, a redemption or a transfer',
    };
  }
  if (c.includes('rwa')) {
    return {
      main: `Mint ${m} of the protocol's yield asset on ${chain} and hold it.`,
      second: second > 0 ? `Hold ${s} of the yield asset through a second mint a week later, so the wallet shows repeated activity.` : `Hold $1,000 of the yield asset through a second mint a week later.`,
      weekly: 'a mint or a redemption',
    };
  }
  if (c.includes('insurance')) {
    return {
      main: `Buy ${m} of cover from ${name} on ${chain} and keep the policy.`,
      second: second > 0 ? `Buy ${s} of cover on a second pool through ${name}, so the wallet shows two policies.` : `Buy $1,000 of cover on a second pool through ${name}.`,
      weekly: 'a cover top-up or a claim check',
    };
  }
  return {
    main: `Deposit ${m} of USDC into ${name} on ${chain} and keep the position open.`,
    second: second > 0 ? `Use ${s} of the ticket for a second position in ${name}'s app on ${chain}, so the wallet shows two kinds of activity.` : `Use $1,000 of the ticket for a second position in ${name}'s app on ${chain}.`,
    weekly: 'a deposit, a swap or a vote',
  };
}

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/**
 * A protocol's farm plan: seven steps, each an action with a cost and a time. The plan is
 * derived from the protocol's own record (category, chains, TVL, age), never from a
 * hand-written list of names. The $5,000 ticket is the plan's size: how it is split
 * between the main and second actions follows the protocol's TVL tier, and the steps'
 * gas follows its chains. The ticket does not enter the payout (see farmEconomics).
 */
export function farmSteps(p: SnapshotProtocol, age: number | null): FarmStep[] {
  const chain = chainOf(p);
  const gas = gasFor(chain);
  const { main, second } = deploySplit(p);
  const hold = holdDaysFor(age);
  const acts = actionsFor(p, main, second, chain);
  const secondChain = p.chains.length > 1 ? p.chains[1]! : null;
  const steps: FarmStep[] = [
    {
      text: `Fund a fresh wallet with $5,000 of USDC on ${chain} and keep its seed phrase offline; this is the only wallet that farms ${p.name}.`,
      cost: `about $${gas} of gas for the first transaction`,
      time: '15 minutes',
      cost_usd: gas,
      minutes: 15,
      per_week: false,
    },
    { text: acts.main, cost: `$${main} of capital and about $${gas} of gas`, time: '15 minutes to set up', cost_usd: gas, minutes: 15, per_week: false },
    { text: acts.second, cost: `about $${gas} of gas`, time: '10 minutes', cost_usd: gas, minutes: 10, per_week: false },
    secondChain === null
      ? {
          text: `Make one qualifying action this week, such as ${acts.weekly}, so the wallet's activity starts in the first seven days.`,
          cost: `about $${gas} of gas`,
          time: '10 minutes',
          cost_usd: gas,
          minutes: 10,
          per_week: false,
        }
      : {
          text: `Repeat the main deposit with $1,000 on ${secondChain} through ${p.name}, so the wallet is active on a second chain.`,
          cost: `about $${gasFor(secondChain)} of gas on ${secondChain}`,
          time: '15 minutes',
          cost_usd: gasFor(secondChain),
          minutes: 15,
          per_week: false,
        },
    {
      text: `Make one qualifying action each week, such as ${acts.weekly}.`,
      cost: `about $${gas} of gas a week`,
      time: '10 minutes a week',
      cost_usd: gas,
      minutes: 10,
      per_week: true,
    },
    {
      text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`,
      cost: `the $5,000 stays in the position`,
      time: `${hold} days`,
      cost_usd: 0,
      minutes: 0,
      per_week: false,
    },
    {
      text: `Before you withdraw, open ${p.name}'s own points or rewards page and claim only from the link it publishes; then write the wallet, the dates and every transaction in a farm log.`,
      cost: 'no fee to check, and never pay to claim',
      time: '15 minutes',
      cost_usd: 0,
      minutes: 15,
      per_week: false,
    },
  ];
  return steps;
}

/**
 * The farm economics of one row, from its steps and its expected value. The
 * payout is the expected value times the pool share per farmer
 * (DROP_POOL_SHARE / FARMERS = 1e-5); the ticket appears only in the steps,
 * whose gas the fees come from, so a bigger or smaller ticket would change
 * the fees and hours, never the payout.
 */
export function farmEconomics(p: SnapshotProtocol, age: number | null, expectedValueUsd: number): FarmEconomics {
  const steps = farmSteps(p, age);
  const hold = holdDaysFor(age);
  const weeks = hold / 7;
  let fees = 0;
  let minutes = 0;
  for (const s of steps) {
    if (s.per_week) {
      fees += s.cost_usd * weeks;
      minutes += s.minutes * weeks;
    } else {
      fees += s.cost_usd;
      minutes += s.minutes;
    }
  }
  const hours = Math.max(minutes / 60, 0.25);
  const payout = expectedValueUsd * (DROP_POOL_SHARE / FARMERS);
  const net = (payout - fees) / hours;
  const verdict = net >= VERDICT_FARM_USD_PER_HOUR ? 'Farm' : net >= VERDICT_MARGINAL_USD_PER_HOUR ? 'Marginal' : 'Skip';
  return { verdict, expected_payout_usd: Math.round(payout), fees_usd: round2(fees), hours: round2(hours), net_usd_per_hour: round2(net) };
}

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  age_days: number | null;
  token_status: 'pre-token';
  on_watchlist: boolean;
  /** Set when the parent-token flag matches this row (watchlist rows only; see parentFlagged). */
  parent_token_note: string | null;
  value_at_launch_usd: number;
  launch_odds: number;
  implied_value_usd: number;
  value_p25_usd: number;
  value_p75_usd: number;
  model: {
    value_intercept: number;
    value_slope: number;
    odds_terms: { label: string; value: number }[];
    age_days: number | null;
  };
  farm_verdict: 'Farm' | 'Marginal' | 'Skip';
  farm_economics: FarmEconomics;
  farm_steps: string[];
}

/** The dashboard's compact view of one row. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  age_days: number | null;
  on_watchlist: boolean;
  parent_token_note: string | null;
  value_at_launch_usd: number;
  launch_odds: number;
  implied_value_usd: number;
  value_p25_usd: number;
  value_p75_usd: number;
  odds_terms: { label: string; value: number }[];
  farm_verdict: 'Farm' | 'Marginal' | 'Skip';
  farm_economics: FarmEconomics;
  farm_steps: string[];
}

/** A live-token protocol: it already trades, so the board shows the market's own value, not a model's. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

/** One token-bearing peer of the value fit, for the detail view's hand-check. */
export interface PeerRow {
  slug: string;
  name: string;
  tvl_usd: number;
  mcap_usd: number;
}

/** The classification counts the dashboard's integrity strip shows. */
export interface IntegrityCounts {
  total: number;
  token_bearing: number;
  pre_token: number;
  /** A symbol recorded but no CoinGecko id and no market cap: neither class above. */
  symbol_only: number;
  watchlist: number;
  rankable: number;
  board: number;
  early: number;
  live: number;
  /** Pre-token rows set aside by the parent-token flag. */
  parent_flagged: number;
}

/** Everything the dashboard needs: the board, the live set, the fits and the checks. */
export interface RadarData {
  as_of: string;
  floor_usd: number;
  model_version: string;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  counts: IntegrityCounts;
  value_fit: ValueFit;
  odds_fit: OddsFit;
  farm: { ticket_usd: number; pool_share: number; farmers: number; farm_at: number; marginal_at: number };
  checksum: string;
  rows: RadarRow[];
  live: LiveRow[];
  /** The parent-token flagged class, set aside from the ranking (see parentFlagged). */
  parent_flagged: ParentFlagRow[];
  /** The value fit's peers, with the market caps the fit was trained on. */
  peers: PeerRow[];
}

/** The snapshot's protocol by slug. */
function bySlug(protocols: SnapshotProtocol[]): Map<string, SnapshotProtocol> {
  return new Map(protocols.map((p) => [p.slug, p]));
}

/** A 32-bit FNV-1a checksum, hex, over the board's slugs and implied values. */
export function boardChecksum(rows: BoardRow[]): string {
  let h = 0x811c9dc5;
  const text = rows.map((r) => `${r.slug}:${r.implied_value_usd};`).join('');
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

/** The protocols the board ranks, strongest expected value first, with ranks 1..n. */
export function buildBoard(snapshot: Snapshot, valueFit: ValueFit, oddsFit: OddsFit): BoardRow[] {
  const index = bySlug(snapshot.protocols);
  const flags = new Map(parentFlagged(snapshot).map((f) => [f.slug, f]));
  const chosen = new Map<string, SnapshotProtocol>();
  // The watchlist is the floor: every slug, even one the snapshot no longer carries (it cannot, but the
  // board's coverage is the gate's row and is never gambled on a missing record).
  for (const slug of snapshot.watchlist) {
    const p = index.get(slug);
    if (p !== undefined) chosen.set(slug, p);
  }
  // The early radar: pre-token protocols below the watchlist floor, by expected value, capped.
  // Never a replacement for a watchlist row: a chosen protocol stays chosen. A parent-flagged
  // protocol is never an early row: it belongs to the flagged class, not the ranking — the one
  // flagged row the board can carry is a watchlist row, which the coverage rule protects.
  const rankable = snapshot.protocols.filter((p) => !chosen.has(p.slug) && !flags.has(p.slug) && isRankable(p) && p.tvl_usd < snapshot.floor_usd);
  const scored = rankable.map((p) => {
    const value = fittedValue(p, valueFit);
    // The odds are rounded to the four decimals the board carries before the expected
    // value is formed, so the dashboard's recompute from the stored figures agrees exactly.
    const odds = round4(fittedOdds(p, snapshot.as_of, oddsFit));
    return { p, value, odds, ev: value * odds };
  });
  scored.sort((a, b) => b.ev - a.ev || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  for (const s of scored.slice(0, EARLY_ROWS)) chosen.set(s.p.slug, s.p);

  const rows = [...chosen.values()].map((p) => {
    const value = fittedValue(p, valueFit);
    const odds = round4(fittedOdds(p, snapshot.as_of, oddsFit));
    const ev = Math.max(1, Math.round(value * odds));
    const age = ageDays(snapshot.as_of, p.listed_at);
    const econ = farmEconomics(p, age, ev);
    return {
      p,
      value,
      odds,
      ev,
      age,
      econ,
      p25: Math.max(1, Math.round(ev * valueFit.p25_factor)),
      p75: Math.max(1, Math.round(ev * valueFit.p75_factor)),
    };
  });
  rows.sort((a, b) => b.ev - a.ev || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  return rows.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    age_days: s.age,
    token_status: 'pre-token',
    on_watchlist: snapshot.watchlist.includes(s.p.slug),
    parent_token_note: flags.has(s.p.slug) ? parentNote(flags.get(s.p.slug)!) : null,
    value_at_launch_usd: s.value,
    launch_odds: round4(s.odds),
    implied_value_usd: s.ev,
    value_p25_usd: s.p25,
    value_p75_usd: s.p75,
    model: {
      value_intercept: valueFit.intercept,
      value_slope: valueFit.slope,
      odds_terms: oddsTerms(s.p, snapshot.as_of, oddsFit),
      age_days: s.age,
    },
    farm_verdict: s.econ.verdict,
    farm_economics: s.econ,
    farm_steps: farmSteps(s.p, s.age).map(stepText),
  }));
}

/** The live-token protocols, by market cap, for the dashboard's Live token view. */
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

/** A board row's compact form for data.js. */
export function radarRow(row: BoardRow): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    age_days: row.age_days,
    on_watchlist: row.on_watchlist,
    parent_token_note: row.parent_token_note,
    value_at_launch_usd: row.value_at_launch_usd,
    launch_odds: row.launch_odds,
    implied_value_usd: row.implied_value_usd,
    value_p25_usd: row.value_p25_usd,
    value_p75_usd: row.value_p75_usd,
    odds_terms: row.model.odds_terms,
    farm_verdict: row.farm_verdict,
    farm_economics: row.farm_economics,
    farm_steps: row.farm_steps,
  };
}

/** Everything the dashboard renders, from the snapshot. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const peers = snapshot.protocols.filter((p) => p.gecko_id !== null && p.mcap_usd !== null && p.mcap_usd > 0 && p.category !== 'CEX');
  const valueFit = fitValue(peers);
  const oddsFit = fitOdds(snapshot);
  const board = buildBoard(snapshot, valueFit, oddsFit);
  const live = liveRows(snapshot);
  const flagged = parentFlagged(snapshot);
  const early = board.filter((r) => !snapshot.watchlist.includes(r.slug)).length;
  const counts: IntegrityCounts = {
    total: snapshot.protocols.length,
    token_bearing: snapshot.protocols.filter((p) => p.gecko_id !== null).length,
    pre_token: snapshot.protocols.filter(isPreToken).length,
    symbol_only: snapshot.protocols.filter((p) => p.gecko_id === null && p.symbol !== null).length,
    watchlist: snapshot.watchlist.length,
    rankable: snapshot.protocols.filter(isRankable).length,
    board: board.length,
    early,
    live: live.length,
    parent_flagged: flagged.length,
  };
  const radar: RadarData = {
    as_of: snapshot.as_of,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: early,
    live_size: live.length,
    counts,
    value_fit: valueFit,
    odds_fit: oddsFit,
    farm: { ticket_usd: FARM_TICKET_USD, pool_share: DROP_POOL_SHARE, farmers: FARMERS, farm_at: VERDICT_FARM_USD_PER_HOUR, marginal_at: VERDICT_MARGINAL_USD_PER_HOUR },
    checksum: boardChecksum(board),
    rows: board.map(radarRow),
    live,
    parent_flagged: flagged,
    peers: peers
      .map((p) => ({ slug: p.slug, name: p.name, tvl_usd: p.tvl_usd, mcap_usd: p.mcap_usd! }))
      .sort((a, b) => (a.slug < b.slug ? -1 : 1)),
  };
  return { board, radar };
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
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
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
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
