# Nonogram Solver — make.fun bounty entry

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/adzinsyariif/nonogram-solver-1202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/adzinsyariif/nonogram-solver-1202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A deterministic nonogram solver in a single `main.ts` (Node 22, no dependencies),
built for the make.fun bounty `nonogram-solver-01-run-20261202`: one run answers
all 10 instances of a set from `/input/<id>/puzzle.txt` to `/output/<id>/solution.txt`.

## How it works

1. **Exact line solving** — for each row/column, a DP over block placements
   (forward/backward automaton tables) computes which cells are filled in every
   valid placement and which are empty in every valid placement, given the cells
   already known.
2. **Propagation** — forced cells are applied and crossing lines re-solved to a
   fixed point.
3. **Probing** — unknown cells (most constrained first, by placement counts) are
   tentatively set both ways with full propagation; a contradiction forces the
   other value, and cells both branches agree on are forced too.
4. **Backtracking search** — depth-first with propagation and limited probing at
   every node, branching on the most constrained unknown cell, majority value
   first (by placement fraction).

Work is budgeted by a deterministic counter (line-DP steps), never by the clock,
so two executions write identical bytes. Instances are solved smallest first,
each getting its area share of the remaining work budget, and every instance
always receives a well-formed `solution.txt`.

## Local run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Practice set (kit): 6/10 instances solved (600,000 points), ~15 s for the whole
set locally, deterministic across runs. Extra generated sets (kit generator,
3 seeds): 5/10, 7/10, 6/10.

## License

MIT — see `LICENSE`.
