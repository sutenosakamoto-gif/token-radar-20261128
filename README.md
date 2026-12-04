# Token Launch Radar — radar-3

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/sutenosakamoto-gif/token-radar-20261128/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/sutenosakamoto-gif/token-radar-20261128/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Entry for make.fun's `token-radar-01` bounty ("Build the best token launch radar").
A Node 22 TypeScript program that reads the sealed DefiLlama snapshot and writes a
ranked board of pre-token protocols, a static dashboard, three screenshots and a dossier.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input /path/to/snapshot.json
node check-gate.mjs out
```

## The model (radar-3)

Two components, fitted at run time on the snapshot's own peer record:

- **Value at launch:** `log10(mcap) = 3.3823 + 0.4721 x log10(tvl)`, OLS over the 119
  token-bearing peers that record a market cap (exchanges excluded). Leave-one-out
  median error x3.36, RMSE x8.04; walk-forward median error x2.20, RMSE x8.89 (87 dated
  peers, train 52 / test 35), against a flat median-ratio baseline of x9.68.
- **Launch odds:** logistic on age in years, log10(chain count) and a category term,
  fitted on the 500 protocols that settle the question — 158 that record a token and
  342 that record none. The 258 protocols with a symbol but no CoinGecko id and no
  market cap are excluded from training (radar-2 counted them as no-token, which
  contradicted the model's own pre-token definition). 5-fold Brier 0.1866 (skill
  +13.7% over the base rate), walk-forward Brier 0.1108 (skill +3.4%). Validation is
  leak-free: category dummies are chosen inside each fold and window, from its
  training rows only, at a 4%-of-rows threshold.
- **Expected value = fitted value x fitted odds** is the ranking key. P25-P75 is the
  expected value times the value fit's residual 25th/75th percentiles (0.317x-4.019x).
- **Parent-token flag:** 18 pre-token protocols whose slug stem matches a launched
  project's stem are set aside as their own class, not ranked (a watchlist one stays
  on the board, flagged). The one hand-audited stem collision, nexus-btc, is excluded
  by a documented list in `lib/model.ts`.

Terms tested and dropped because they failed to improve both held-out tests: for the
value fit, growth, age, chain count and category, a TVL quadratic term, a pass-through
dummy, train-side dust exclusion, Huber/L1 losses and symbol aggregation; for the odds
fit, TVL and growth, and on the corrected labels TVL again, category-relative TVL, an
age-squared term and a multi-chain flag. Two alternative label definitions (counting
symbol-only protocols as token-bearing, with or without duplicate-symbol weights)
were rejected as a mixture effect.

## Farm economics

Plans are sized at a $5,000 ticket: the ticket splits across the plan's steps and
sets their gas, and nothing else — the payout does not use it. Expected payout =
expected value x 1e-5 (a 10% pool shared by 10,000 farmers), minus gas, over the
plan's hours. Verdict: Farm at $10/h or more, Marginal at $2/h or more, else Skip.

## Layout

- `main.ts` — entrypoint: reads the snapshot, writes `/output`
- `lib/model.ts` — parsing, fitting, board, farm plans, dashboard data
- `vendor/makefun-board.ts` — the kit's dossier library, copied byte for byte
- `dashboard/` — static page (index.html, app.css, app.js; 42,807 bytes total)
- `screenshots/` — board, detail (rank 1, USDD), filtered (category Lending)
- `check-gate.mjs` — local replica of the gate's seven rows
- `out/` — local build output (not committed)

## License

MIT. See LICENSE.
