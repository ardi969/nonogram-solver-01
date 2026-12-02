// Nonogram solver — written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Reads /input/<id>/puzzle.txt for every instance id, writes
// /output/<id>/solution.txt: one line per row, '#' filled, '.' empty.
// Node 22, no dependencies, no network, no clock reads, fully
// deterministic: the same input always produces the same bytes.
//
// Method: exact line solving by dynamic programming over block
// placements (prefix/suffix feasibility tables), iterated to a fixed
// point over rows and columns; single-cell probing (try both values,
// keep the one that does not contradict) to harvest deductions plain
// line solving misses; then depth-first search branching on whole
// line placements when few, else on one unknown cell. All work is
// bounded by counted budgets (nodes, probe operations), never by the
// clock, so the whole set always finishes inside the 60 s wall; a
// puzzle that exhausts its budget is answered with a format-valid
// best-effort grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets (counted, never clock-based: deterministic). Probe
// operations and search nodes are shared across the whole set. The
// node cap is small on purpose: puzzles the search cannot crack in
// ~1,000 nodes are, in practice, not cracked in 20,000 either, and
// the wall budget must survive the four large puzzles of every set.
const GLOBAL_NODE_BUDGET = 12000;
const FIRST_PASS_NODE_CAP = 1000;
const GLOBAL_PROBE_BUDGET = 120000;
const FIRST_PASS_PROBE_CAP = 30000;

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

// ---------------------------------------------------------------- puzzle

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------- line solver
//
// For one line of length n with block clue b[0..k-1] and known cells
// (UNKNOWN / FILLED / EMPTY), decide for every cell whether it can be
// filled / can be empty in some placement consistent with the known
// cells. pref[j][p]: the first j blocks fit in the first p cells with
// every cell after the last of them (up to p) empty. suff[j][p]:
// blocks j..k-1 fit in cells [p, n) with every cell before the first
// of them (from p) empty. Both are built in O(k*n).
//
// Scratch buffers are reused across calls (single-threaded, and the
// caller consumes the result before the next call).

const MAXN = 70;
const MAXK = 40;
const _fillPref = new Int32Array(MAXN + 1);
const _emptyPref = new Int32Array(MAXN + 1);
const _pref = new Uint8Array((MAXK + 1) * (MAXN + 1));
const _suff = new Uint8Array((MAXK + 1) * (MAXN + 1));
const _canFill = new Uint8Array(MAXN);
const _canEmpty = new Uint8Array(MAXN);
const _fcount = new Float64Array((MAXK + 1) * (MAXN + 1));

function solveLine(n, clue, known) {
  const k = clue.length;
  const stride = n + 1;
  for (let i = 0; i < n; i++) {
    _fillPref[i + 1] = _fillPref[i] + (known[i] === FILLED ? 1 : 0);
    _emptyPref[i + 1] = _emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const noFill = (a, b) => _fillPref[b] - _fillPref[a] === 0;
  const noEmpty = (a, b) => _emptyPref[b] - _emptyPref[a] === 0;

  // pref[j][p], j in 0..k, p in 0..n.
  for (let p = 0; p <= n; p++) _pref[p] = noFill(0, p) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const row = j * stride;
    const prev = (j - 1) * stride;
    _pref[row] = 0; // j blocks cannot fit in 0 cells (scratch reuse: reset)
    for (let p = 1; p <= n; p++) {
      let v = 0;
      if (_pref[row + p - 1] && known[p - 1] !== FILLED) v = 1;
      if (!v && p >= b) {
        const s = p - b;
        if (noEmpty(s, p)) {
          if (s === 0) {
            if (j - 1 === 0) v = 1;
          } else if (known[s - 1] !== FILLED && _pref[prev + s - 1]) {
            v = 1;
          }
        }
      }
      _pref[row + p] = v;
    }
  }
  if (!_pref[k * stride + n]) return null; // no placement: contradiction

  // suff[j][p], j in 0..k, p in 0..n.
  for (let p = 0; p <= n; p++) _suff[k * stride + p] = noFill(p, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const row = j * stride;
    const next = (j + 1) * stride;
    _suff[row + n] = 0; // blocks j.. cannot fit in 0 cells (scratch reuse: reset)
    for (let p = n - 1; p >= 0; p--) {
      let v = 0;
      if (_suff[row + p + 1] && known[p] !== FILLED) v = 1;
      if (!v && p + b <= n) {
        const e = p + b;
        if (noEmpty(p, e)) {
          if (e === n) {
            if (j + 1 === k) v = 1;
          } else if (known[e] !== FILLED && _suff[next + e + 1]) {
            v = 1;
          }
        }
      }
      _suff[row + p] = v;
    }
  }

  // Per-cell possibilities.
  for (let i = 0; i < n; i++) {
    _canFill[i] = 0;
    _canEmpty[i] = 0;
  }
  for (let i = 0; i < n; i++) {
    if (known[i] === FILLED) continue; // a known-filled cell cannot be empty
    for (let j = 0; j <= k; j++) {
      if (_pref[j * stride + i] && _suff[j * stride + i + 1]) {
        _canEmpty[i] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      if (!noEmpty(s, e)) continue;
      const prevOk = s === 0 ? j === 0 : known[s - 1] !== FILLED && _pref[j * stride + s - 1];
      if (!prevOk) continue;
      const nextOk = e === n ? j + 1 === k : known[e] !== FILLED && _suff[(j + 1) * stride + e + 1];
      if (!nextOk) continue;
      for (let i = s; i < e; i++) _canFill[i] = 1;
    }
  }
  return { canFill: _canFill, canEmpty: _canEmpty };
}

// ---------------------------------------------------------------- placement counting
//
// Count the valid placements of one line (capped at `cap`), with the
// same recurrence as solveLine's pref table but counting instead of
// deciding existence. Used to pick the most constrained line to
// branch on, and to enumerate its placements.
function countPlacements(n, clue, known, cap) {
  const k = clue.length;
  const stride = n + 1;
  for (let i = 0; i < n; i++) {
    _fillPref[i + 1] = _fillPref[i] + (known[i] === FILLED ? 1 : 0);
    _emptyPref[i + 1] = _emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const noFill = (a, b) => _fillPref[b] - _fillPref[a] === 0;
  const noEmpty = (a, b) => _emptyPref[b] - _emptyPref[a] === 0;
  for (let p = 0; p <= n; p++) _fcount[p] = noFill(0, p) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const row = j * stride;
    const prev = (j - 1) * stride;
    _fcount[row] = 0; // j blocks cannot fit in 0 cells (scratch reuse: reset)
    for (let p = 1; p <= n; p++) {
      let v = 0;
      if (known[p - 1] !== FILLED) v += _fcount[row + p - 1];
      if (p >= b) {
        const s = p - b;
        if (noEmpty(s, p)) {
          if (s === 0) {
            if (j - 1 === 0) v += 1;
          } else if (known[s - 1] !== FILLED) {
            v += _fcount[prev + s - 1];
          }
        }
      }
      _fcount[row + p] = v > cap ? cap : v;
    }
  }
  return _fcount[k * stride + n];
}

// Enumerate the valid placements of one line (each a full Int8Array of
// FILLED/EMPTY), stopping after `limit` placements or `stepCap` search
// steps. Returns { list, complete, steps }: complete is true only when
// every placement was enumerated; callers must branch on the list only
// then (and only when it is short).
function enumeratePlacements(n, clue, known, limit, stepCap) {
  const list = [];
  const cells = new Int8Array(n);
  let steps = 0;
  let cut = false;
  const k = clue.length;
  // Cells the blocks bi..k-1 need at minimum (blocks plus separators).
  const minNeed = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) {
    minNeed[j] = minNeed[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  }
  function rec(bi, pos) {
    if (cut || list.length > limit) return;
    if (++steps > stepCap) {
      cut = true;
      return;
    }
    if (bi === k) {
      for (let i = pos; i < n; i++) {
        if (known[i] === FILLED) return;
        cells[i] = EMPTY;
      }
      list.push(cells.slice());
      for (let i = pos; i < n; i++) cells[i] = UNKNOWN;
      return;
    }
    const b = clue[bi];
    const startMin = bi === 0 ? pos : pos + 1;
    for (let s = startMin; s + b <= n; s++) {
      if (cut || list.length > limit) return;
      // After this block (ending at s+b), the rest needs a separator
      // plus minNeed[bi+1] cells; larger s only needs more.
      if (bi + 1 < k && s + b + 1 + minNeed[bi + 1] > n) break;
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (known[i] === FILLED) {
          ok = false;
          break;
        }
        cells[i] = EMPTY;
      }
      if (ok) {
        for (let i = s; i < s + b; i++) {
          if (known[i] === EMPTY) {
            ok = false;
            break;
          }
        }
      }
      if (ok) {
        for (let i = s; i < s + b; i++) cells[i] = FILLED;
        rec(bi + 1, s + b);
        for (let i = s; i < s + b; i++) cells[i] = UNKNOWN;
      }
      for (let i = pos; i < s; i++) cells[i] = UNKNOWN;
      if (known[s] === FILLED) break;
    }
  }
  rec(0, 0);
  return { list, complete: !cut && list.length <= limit, steps };
}

// ---------------------------------------------------------------- propagation

// One puzzle's working state. Unknown counts are tracked
// incrementally so branching choices stay cheap.
class Puzzle {
  constructor(parsed) {
    this.w = parsed.width;
    this.h = parsed.height;
    this.rowClues = parsed.rows;
    this.colClues = parsed.cols;
    this.grid = new Int8Array(this.w * this.h); // UNKNOWN everywhere
    this.unknown = this.w * this.h;
    this.rowUnk = new Int32Array(this.h).fill(this.w);
    this.colUnk = new Int32Array(this.w).fill(this.h);
  }
  clone() {
    const p = Object.create(Puzzle.prototype);
    p.w = this.w;
    p.h = this.h;
    p.rowClues = this.rowClues;
    p.colClues = this.colClues;
    p.grid = this.grid.slice();
    p.unknown = this.unknown;
    p.rowUnk = this.rowUnk.slice();
    p.colUnk = this.colUnk.slice();
    return p;
  }
  cell(x, y) {
    return this.grid[y * this.w + x];
  }
  setCell(x, y, v) {
    const i = y * this.w + x;
    if (this.grid[i] === UNKNOWN && v !== UNKNOWN) {
      this.unknown--;
      this.rowUnk[y]--;
      this.colUnk[x]--;
    }
    this.grid[i] = v;
  }
}

function countUnknown(puz) {
  return puz.unknown;
}

// Propagate line deductions to a fixed point. Returns false on
// contradiction, true when stable. `dirty` is a worklist of line ids:
// rows 0..h-1, columns h..h+w-1 (null = all lines).
function propagate(puz, dirty) {
  const w = puz.w;
  const h = puz.h;
  const inQueue = new Uint8Array(h + w);
  const queue = [];
  const enqueue = (id) => {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  if (dirty) {
    for (const id of dirty) enqueue(id);
  } else {
    for (let id = 0; id < h + w; id++) enqueue(id);
  }
  const line = new Int8Array(Math.max(w, h));
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    let n;
    let clue;
    let isRow;
    if (id < h) {
      isRow = true;
      n = w;
      clue = puz.rowClues[id];
      for (let x = 0; x < w; x++) line[x] = puz.cell(x, id);
    } else {
      isRow = false;
      n = h;
      clue = puz.colClues[id - h];
      for (let y = 0; y < h; y++) line[y] = puz.cell(id - h, y);
    }
    const res = solveLine(n, clue, line);
    if (res === null) return false;
    for (let i = 0; i < n; i++) {
      if (line[i] !== UNKNOWN) continue;
      let v = UNKNOWN;
      if (res.canFill[i] && !res.canEmpty[i]) v = FILLED;
      else if (res.canEmpty[i] && !res.canFill[i]) v = EMPTY;
      if (v === UNKNOWN) continue;
      if (isRow) {
        puz.setCell(i, id, v);
        enqueue(h + i);
      } else {
        puz.setCell(id - h, i, v);
        enqueue(i);
      }
    }
  }
  return true;
}

// Single-cell probing: for every unknown cell, try both values with
// propagation; a value that contradicts forces the other one. Repeats
// rounds until a round deduces nothing, the probe budget runs out, or
// a round's yield is too poor to be worth continuing. Returns false
// when the puzzle is shown unsatisfiable (the generator guarantees a
// solution, so this means a bug or a budget cut), true otherwise.
// `budget` counts probe attempts (one clone + propagation each).
function probe(puz, budget) {
  let guard = 0;
  while (budget.left > 0 && puz.unknown > 0) {
    if (++guard > 40) break;
    let deduced = 0;
    let spent = 0;
    for (let y = 0; y < puz.h; y++) {
      for (let x = 0; x < puz.w; x++) {
        if (puz.cell(x, y) !== UNKNOWN) continue;
        if (budget.left <= 0) break;
        let fillOk = true;
        let emptyOk = true;
        const c1 = puz.clone();
        c1.setCell(x, y, FILLED);
        budget.left--;
        spent++;
        if (!propagate(c1, [y, puz.h + x])) fillOk = false;
        if (fillOk) {
          const c2 = puz.clone();
          c2.setCell(x, y, EMPTY);
          budget.left--;
          spent++;
          if (!propagate(c2, [y, puz.h + x])) emptyOk = false;
        }
        if (!fillOk && !emptyOk) return false;
        if (!fillOk) {
          puz.setCell(x, y, EMPTY);
          if (!propagate(puz, [y, puz.h + x])) return false;
          deduced++;
        } else if (!emptyOk) {
          puz.setCell(x, y, FILLED);
          if (!propagate(puz, [y, puz.h + x])) return false;
          deduced++;
        }
      }
      if (budget.left <= 0) break;
    }
    if (deduced === 0) break;
    // A round that spent many probes for almost no deductions is not
    // worth repeating on this puzzle.
    if (deduced * 500 < spent) break;
  }
  return true;
}

// Find the line (row or column) with the fewest unknown cells and
// return its description, or null when nothing is unknown.
function pickBranchLine(puz) {
  const w = puz.w;
  const h = puz.h;
  let bestCount = Infinity;
  let best = null;
  for (let y = 0; y < h; y++) {
    const c = puz.rowUnk[y];
    if (c > 0 && c < bestCount) {
      bestCount = c;
      const known = new Int8Array(w);
      for (let x = 0; x < w; x++) known[x] = puz.cell(x, y);
      best = { isRow: true, idx: y, n: w, clue: puz.rowClues[y], known };
    }
  }
  for (let x = 0; x < w; x++) {
    const c = puz.colUnk[x];
    if (c > 0 && c < bestCount) {
      bestCount = c;
      const known = new Int8Array(h);
      for (let y = 0; y < h; y++) known[y] = puz.cell(x, y);
      best = { isRow: false, idx: x, n: h, clue: puz.colClues[x], known };
    }
  }
  return best;
}

// Pick the unknown cell on the line (row or column) with the fewest
// unknown cells: the most constrained place to branch.
function pickBranchCell(puz) {
  const line = pickBranchLine(puz);
  if (line === null) return [-1, -1];
  if (line.isRow) {
    for (let x = 0; x < line.n; x++) {
      if (puz.cell(x, line.idx) === UNKNOWN) return [x, line.idx];
    }
  } else {
    for (let y = 0; y < line.n; y++) {
      if (puz.cell(line.idx, y) === UNKNOWN) return [line.idx, y];
    }
  }
  return [-1, -1];
}

function applyLine(puz, line, placement) {
  if (line.isRow) {
    for (let x = 0; x < line.n; x++) puz.setCell(x, line.idx, placement[x]);
  } else {
    for (let y = 0; y < line.n; y++) puz.setCell(line.idx, y, placement[y]);
  }
}

// Lines crossing the branched line: setting a whole row dirties every
// column, and vice versa.
function crossingDirty(puz, line) {
  const out = [];
  if (line.isRow) {
    for (let x = 0; x < puz.w; x++) out.push(puz.h + x);
  } else {
    for (let y = 0; y < puz.h; y++) out.push(y);
  }
  return out;
}

// Depth-first search with propagation. `budget` is a shared object
// { left: number } counting search nodes. `dirty` lists the lines
// whose cells changed since the last propagation (null = all lines):
// only those lines (and the ones their deductions touch) are
// re-solved, which keeps each search node cheap. Returns a solved
// puzzle, or null when the budget ran out or the puzzle is
// unsatisfiable (the generator guarantees at least one solution, so
// null means budget).
const DBG = { nodes: 0, enumCalls: 0, enumSteps: 0, enumBranched: 0, cellBranches: 0 };
function search(puz, budget, dirty) {
  if (budget.left <= 0) return null;
  budget.left--;
  DBG.nodes++;
  if (!propagate(puz, dirty)) return null;
  if (puz.unknown === 0) return puz;
  if (budget.left <= 0) return null;
  // Branch on the most constrained line: when it has few valid
  // placements, try each whole placement in turn (one decision fixes
  // the entire line); otherwise fall back to one unknown cell.
  const line = pickBranchLine(puz);
  if (line !== null) {
    // Cap 257 distinguishes "exactly 256 or fewer" from "more": only
    // enumerate when the true count is known and small.
    const count = countPlacements(line.n, line.clue, line.known, 257);
    if (count >= 2 && count <= 256) {
      const { list, complete, steps } = enumeratePlacements(line.n, line.clue, line.known, 256, 20000);
      DBG.enumCalls++;
      DBG.enumSteps += steps;
      if (complete && list.length === count) {
        DBG.enumBranched++;
        for (const pl of list) {
          const next = puz.clone();
          applyLine(next, line, pl);
          const solved = search(next, budget, crossingDirty(puz, line));
          if (solved !== null) return solved;
          if (budget.left <= 0) return null;
        }
        return null;
      }
    }
  }
  DBG.cellBranches++;
  const [bx, by] = pickBranchCell(puz);
  if (bx < 0) return puz;
  for (const v of [FILLED, EMPTY]) {
    const next = puz.clone();
    next.setCell(bx, by, v);
    const solved = search(next, budget, [by, puz.h + bx]);
    if (solved !== null) return solved;
    if (budget.left <= 0) return null;
  }
  return null;
}

function solveOne(parsed, nodeBudget, probeBudget) {
  const puz = new Puzzle(parsed);
  if (!propagate(puz)) return null;
  if (puz.unknown > 0) {
    if (!probe(puz, probeBudget)) return null;
  }
  return search(puz, nodeBudget, null);
}

function gridText(puz, w, h) {
  const lines = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += puz.cell(x, y) === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------- main

function main() {
  const ids = readdirSync(IN).sort();
  const parsed = new Map();
  for (const id of ids) {
    parsed.set(id, parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')));
  }
  const nodeBudget = { left: GLOBAL_NODE_BUDGET };
  const probeBudget = { left: GLOBAL_PROBE_BUDGET };
  const solved = new Map();
  const stats = process.env.NONO_STATS === '1';
  for (const id of ids) {
    const p = parsed.get(id);
    const nodeCap = Math.min(FIRST_PASS_NODE_CAP, nodeBudget.left);
    const probeCap = Math.min(FIRST_PASS_PROBE_CAP, probeBudget.left);
    const nb = { left: nodeCap };
    const pb = { left: probeCap };
    const r = solveOne(p, nb, pb);
    const nodesUsed = nodeCap - nb.left;
    const probesUsed = probeCap - pb.left;
    nodeBudget.left -= nodesUsed;
    probeBudget.left -= probesUsed;
    if (stats) {
      console.error(`[stats] ${id} ${p.width}x${p.height} nodes-used=${nodesUsed} probes-used=${probesUsed} solved=${r !== null}`);
    }
    if (r !== null) {
      solved.set(id, r);
    }
  }
  // No second pass: a puzzle the first pass could not finish within
  // its counted budget is, in practice, not finished by more of the
  // same search; spending the remaining budget on it would only risk
  // the 60 s wall for no expected gain.
  for (const id of ids) {
    const p = parsed.get(id);
    const r = solved.get(id);
    mkdirSync(join(OUT, id), { recursive: true });
    if (r !== undefined) {
      writeFileSync(join(OUT, id, 'solution.txt'), gridText(r, p.width, p.height));
    } else {
      // Best effort: a format-valid grid (line deductions only, the
      // rest empty). Scores 0 for this puzzle, but the answer counts
      // as answered and the run stays inside the wall.
      const puz = new Puzzle(p);
      propagate(puz);
      writeFileSync(join(OUT, id, 'solution.txt'), gridText(puz, p.width, p.height));
    }
  }
}

main();
