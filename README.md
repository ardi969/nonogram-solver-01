# Nonogram Solver

A nonogram (paint-by-numbers) solver written from scratch for
[make.fun's "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in prizes).

## Run it

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` for every instance id and writes
`/output/<id>/solution.txt` (one line per row, `#` filled, `.` empty).
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths for
local runs. Node 22, no dependencies, no network, fully deterministic.

## How it works

- **Exact line solving** by dynamic programming over block placements
  (prefix/suffix feasibility tables, O(blocks × length) per line),
  iterated to a fixed point over rows and columns.
- **Single-cell probing**: try both values for an unknown cell with
  propagation; a value that contradicts forces the other one.
- **Depth-first search** branching on whole line placements when a
  line has few valid placements, otherwise on one unknown cell.
- All work is bounded by counted budgets (search nodes, probe
  operations), never by the clock, so a run always finishes inside
  the 60 s wall; a puzzle that exhausts its budget is answered with
  a format-valid best-effort grid.

## Practice set score

600,000 / 1,000,000 on the kit's practice set (6 of 10 puzzles solved,
all 10 answered in the stated format), in ~10 s locally.

## License

MIT
