# Token Launch Radar — radar-2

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

## The model (radar-2)

Two components, fitted at run time on the snapshot's own peer record:

- **Value at launch:** `log10(mcap) = 3.3823 + 0.4721 x log10(tvl)`, OLS over the 119
  token-bearing peers that record a market cap (exchanges excluded). Leave-one-out
  error x8.04, walk-forward error x8.89, against a flat median-ratio baseline of x9.68.
- **Launch odds:** logistic on age in years, log10(chain count) and a category term,
  fitted on all 758 protocols. 5-fold Brier 0.1567, walk-forward Brier 0.0819,
  base-rate Brier 0.1650.
- **Expected value = fitted value x fitted odds** is the ranking key. P25-P75 is the
  expected value times the value fit's residual 25th/75th percentiles (0.317x-4.019x).

Terms tested and dropped because they failed to improve both held-out tests: for the
value fit, growth, age, chain count and category; for the odds fit, TVL and growth.

## Farm economics

Plans assume a $5,000 ticket. Expected payout = expected value x 10% pool share /
10,000 farmers, minus gas, over the plan's hours. Verdict: Farm at $10/h or more,
Marginal at $2/h or more, else Skip.

## Layout

- `main.ts` — entrypoint: reads the snapshot, writes `/output`
- `lib/model.ts` — parsing, fitting, board, farm plans, dashboard data
- `vendor/makefun-board.ts` — the kit's dossier library, copied byte for byte
- `dashboard/` — static page (index.html, app.css, app.js; 34,814 bytes total)
- `screenshots/` — board, detail (rank 1, Veda), filtered (category Lending)
- `check-gate.mjs` — local replica of the gate's seven rows
- `out/` — local build output (not committed)

## License

MIT. See LICENSE.
