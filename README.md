# Nonogram Solver v2

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Wahyupurnomoaji21/nonogram-solver-01-v2/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Wahyupurnomoaji21/nonogram-solver-01-v2/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the [make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202)
`nonogram-solver-01-run-20261202` ($150). One run answers all 10 puzzles of a set
in under 60 seconds, deterministically (no clock, no randomness, no network).

## How it works

DPLL-style constraint engine, written from scratch (no belief propagation):

1. **Exact line solving** — forward/backward DP over each row/column clue,
   counting placements (capped) and deriving forced cells. A worklist
   re-scans a line only when one of its cells changes.
2. **Consensus** — when propagation stalls, the line with the fewest
   remaining placements is enumerated; every placement is propagated and
   only what all survivors agree on is kept.
3. **Full probing with intersection** — every undecided cell is tried both
   ways with propagation. A value that contradicts forces the other; when
   both values survive, the cells the two trials agree on are forced too.
4. **Search** — depth-first search with probing settle at every node,
   branching on the first undecided cell of the most constrained line,
   with restarts over geometrically growing node budgets. All budgets are
   counted in work (line scans), never in wall-clock time, so two runs
   are byte-identical.
5. **Adaptive work budgets** — per-puzzle caps tiered by size, with a
   global cap across the set, so a hard set stays inside the wall.

## Local results (official kit scorer)

| Set | Score | Solved |
| --- | --- | --- |
| Practice | 600.000 | 6/10 |
| Fresh set 1 | 600.000 | 6/10 |
| Fresh set 2 | 500.000 | 5/10 |

Small and medium puzzles (up to ~50 a side) are solved by propagation +
probing + search. The 60–70 puzzles stay hard for exact search: probing
teaches almost nothing there and the search tree is too wide, so this
version leaves them unanswered (a format-valid grid is still written for
every instance).

## Run

```sh
MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=<output dir> node main.ts
```

No dependencies, only `node:fs` and `node:path`. Node 22.
