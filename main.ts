// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach:
//   1. Exact line solving: for each row/column, a DP over block placements
//      computes which cells are filled in every valid placement and which are
//      empty in every valid placement, given the cells already known.
//   2. Propagation: forced cells are applied and crossing lines re-solved to a
//      fixed point.
//   3. Probing: each unknown cell is tentatively set both ways with full
//      propagation; a contradiction forces the other value, and cells set to
//      the same value in both branches are forced too.
//   4. Depth-first backtracking search with propagation at every node,
//      branching on the most constrained unknown cell.
// Work is budgeted by a deterministic counter (line-DP steps), never by the
// clock, so two executions write identical bytes. Every instance always gets
// a well-formed solution.txt, even if its work budget runs out.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work counter: one unit per line-DP inner step.
let workLeft = 0;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string): number[] => {
    const parts = s.trim().split(/\s+/).map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < height!; r++) rowClues.push(clue(lines[1 + r]!));
  for (let c = 0; c < width!; c++) colClues.push(clue(lines[1 + height! + c]!));
  return { width: width!, height: height!, rowClues, colClues };
}

// Solve one line exactly. `cells` holds current states (length n), `blocks`
// the clue. Returns null on contradiction, otherwise an array of forced
// states (UNKNOWN where the cell can still be either value).
//
// DP formulation with four tables over positions i and block counts b:
//   P[i][b]: cells[0..i-1] hold blocks[0..b-1], cell i-1 empty (or i == 0).
//   Q[i][b]: cells[0..i-1] hold blocks[0..b-1], block b-1 ends at cell i-1.
//   R[i][b]: cells[i..n-1] hold blocks[b..k-1], cell i-1 empty (or i == 0).
//   S[i][b]: cells[i..n-1] hold blocks[b..k-1], block b starts at cell i.
// A cell is possibly filled if it lies in some block placement joining a P
// prefix to an R suffix; possibly empty if a (P or Q) prefix and an R suffix
// straddle it with the cell itself as the empty separator.
// Reusable scratch buffers for solveLine (single-threaded, non-reentrant).
let slP = new Uint8Array(0);
let slQ = new Uint8Array(0);
let slR = new Uint8Array(0);
let slS = new Uint8Array(0);
let slPrefix = new Int32Array(0);
let slCanFill = new Uint8Array(0);
let slCanEmpty = new Uint8Array(0);
let slOut = new Int8Array(0);

function solveLine(cells: Int8Array, blocks: number[]): Int8Array | null {
  const n = cells.length;
  const k = blocks.length;
  const W = k + 1;
  const size = (n + 1) * W;
  if (slP.length < size) {
    slP = new Uint8Array(size);
    slQ = new Uint8Array(size);
    slR = new Uint8Array(size);
    slS = new Uint8Array(size);
  }
  if (slPrefix.length < n + 1) {
    slPrefix = new Int32Array(n + 1);
    slCanFill = new Uint8Array(n);
    slCanEmpty = new Uint8Array(n);
    slOut = new Int8Array(n);
  }
  const P = slP;
  const Q = slQ;
  const R = slR;
  const S = slS;
  P.fill(0, 0, size);
  Q.fill(0, 0, size);
  R.fill(0, 0, size);
  S.fill(0, 0, size);
  const emptyPrefix = slPrefix;
  for (let j = 0; j < n; j++) emptyPrefix[j + 1] = emptyPrefix[j]! + (cells[j] === EMPTY ? 1 : 0);

  // Forward tables.
  P[0] = 1;
  for (let i = 1; i <= n; i++) {
    const iW = i * W;
    for (let b = 1; b <= k; b++) {
      const L = blocks[b - 1]!;
      const s = i - L;
      if (s >= 0 && P[s * W + b - 1] && emptyPrefix[s + L]! - emptyPrefix[s]! === 0) Q[iW + b] = 1;
    }
    if (cells[i - 1] !== FILLED) {
      const pW = (i - 1) * W;
      for (let b = 0; b <= k; b++) {
        if (P[pW + b] || Q[pW + b]) P[iW + b] = 1;
      }
    }
    workLeft -= W;
  }
  if (!P[n * W + k] && !Q[n * W + k]) return null; // no placement fits

  // Backward tables.
  R[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const iW = i * W;
    for (let b = 0; b < k; b++) {
      const L = blocks[b]!;
      if (i + L <= n && emptyPrefix[i + L]! - emptyPrefix[i]! === 0) {
        const joins = i + L === n ? b + 1 === k : cells[i + L] !== FILLED && R[(i + L + 1) * W + b + 1];
        if (joins) S[iW + b] = 1;
      }
    }
    const nW = (i + 1) * W;
    const cellNotFilled = cells[i] !== FILLED;
    for (let b = 0; b <= k; b++) {
      if (S[iW + b] || (cellNotFilled && R[nW + b])) R[iW + b] = 1;
    }
    workLeft -= W;
  }

  const canFill = slCanFill;
  const canEmpty = slCanEmpty;
  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);
  for (let b = 0; b < k; b++) {
    const L = blocks[b]!;
    for (let s = 0; s + L <= n; s++) {
      if (!P[s * W + b] || emptyPrefix[s + L]! - emptyPrefix[s]! !== 0) continue;
      const joins = s + L === n ? b + 1 === k : cells[s + L] !== FILLED && R[(s + L + 1) * W + b + 1];
      if (joins) for (let j = s; j < s + L; j++) canFill[j] = 1;
    }
  }
  for (let j = 0; j < n; j++) {
    if (cells[j] === FILLED) continue;
    const jW = j * W;
    const nW = (j + 1) * W;
    for (let b = 0; b <= k; b++) {
      if ((P[jW + b] || Q[jW + b]) && R[nW + b]) { canEmpty[j] = 1; break; }
    }
  }

  const out = slOut;
  for (let j = 0; j < n; j++) {
    if (canFill[j] && !canEmpty[j]) out[j] = FILLED;
    else if (canEmpty[j] && !canFill[j]) out[j] = EMPTY;
    else if (!canFill[j] && !canEmpty[j]) return null;
    else out[j] = UNKNOWN;
  }
  return out.subarray(0, n);
}

// Count placements of a line (capped) and, per cell, in how many placements
// it is filled. Same P/Q/R/S automaton as solveLine but with counts instead
// of booleans. Used to order probing and branching: cells in lines with few
// placements are the most constrained.
const COUNT_CAP = 1e12;
// Reusable scratch buffers for countLine (single-threaded, non-reentrant).
let clP = new Float64Array(0);
let clQ = new Float64Array(0);
let clR = new Float64Array(0);
let clS = new Float64Array(0);
let clPrefix = new Int32Array(0);
let clFilled = new Float64Array(0);

function countLine(cells: Int8Array, blocks: number[]): { total: number; filled: Float64Array } {
  const n = cells.length;
  const k = blocks.length;
  const W = k + 1;
  const size = (n + 1) * W;
  if (clP.length < size) {
    clP = new Float64Array(size);
    clQ = new Float64Array(size);
    clR = new Float64Array(size);
    clS = new Float64Array(size);
  }
  if (clPrefix.length < n + 1) {
    clPrefix = new Int32Array(n + 1);
    clFilled = new Float64Array(n);
  }
  const P = clP;
  const Q = clQ;
  const R = clR;
  const S = clS;
  P.fill(0, 0, size);
  Q.fill(0, 0, size);
  R.fill(0, 0, size);
  S.fill(0, 0, size);
  const emptyPrefix = clPrefix;
  for (let j = 0; j < n; j++) emptyPrefix[j + 1] = emptyPrefix[j]! + (cells[j] === EMPTY ? 1 : 0);
  const add = (t: Float64Array, idx: number, v: number) => {
    const nv = t[idx]! + v;
    t[idx] = nv > COUNT_CAP ? COUNT_CAP : nv;
  };

  P[0] = 1;
  for (let i = 1; i <= n; i++) {
    const iW = i * W;
    for (let b = 1; b <= k; b++) {
      const L = blocks[b - 1]!;
      const s = i - L;
      if (s >= 0 && P[s * W + b - 1]! > 0 && emptyPrefix[s + L]! - emptyPrefix[s]! === 0) add(Q, iW + b, P[s * W + b - 1]!);
    }
    if (cells[i - 1] !== FILLED) {
      const pW = (i - 1) * W;
      for (let b = 0; b <= k; b++) add(P, iW + b, P[pW + b]! + Q[pW + b]!);
    }
    workLeft -= W;
  }
  R[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const iW = i * W;
    for (let b = 0; b < k; b++) {
      const L = blocks[b]!;
      if (i + L <= n && emptyPrefix[i + L]! - emptyPrefix[i]! === 0) {
        const ways = i + L === n ? (b + 1 === k ? 1 : 0) : cells[i + L] !== FILLED ? R[(i + L + 1) * W + b + 1]! : 0;
        if (ways > 0) add(S, iW + b, ways);
      }
    }
    const nW = (i + 1) * W;
    const cellNotFilled = cells[i] !== FILLED;
    for (let b = 0; b <= k; b++) {
      add(R, iW + b, S[iW + b]! + (cellNotFilled ? R[nW + b]! : 0));
    }
    workLeft -= W;
  }
  const total = Math.min(COUNT_CAP, P[n * W + k]! + Q[n * W + k]!);
  const filled = clFilled;
  filled.fill(0, 0, n);
  for (let b = 0; b < k; b++) {
    const L = blocks[b]!;
    for (let s = 0; s + L <= n; s++) {
      const pre = P[s * W + b]!;
      if (pre === 0 || emptyPrefix[s + L]! - emptyPrefix[s]! !== 0) continue;
      const ways = s + L === n ? (b + 1 === k ? 1 : 0) : cells[s + L] !== FILLED ? R[(s + L + 1) * W + b + 1]! : 0;
      if (ways === 0) continue;
      const w = Math.min(COUNT_CAP, pre * ways);
      for (let j = s; j < s + L; j++) filled[j] = Math.min(COUNT_CAP, filled[j]! + w);
    }
  }
  return { total, filled: filled.subarray(0, n) };
}

class Solver {
  p: Puzzle;
  grid: Int8Array;
  // Line indexes: rows 0..height-1, cols height..height+width-1.
  lineCells: Int32Array[]; // cell indexes per line, in order
  lineClues: number[][];

  constructor(p: Puzzle) {
    this.p = p;
    this.grid = new Int8Array(p.width * p.height);
    this.lineCells = [];
    this.lineClues = [];
    for (let r = 0; r < p.height; r++) {
      const cells = new Int32Array(p.width);
      for (let c = 0; c < p.width; c++) cells[c] = r * p.width + c;
      this.lineCells.push(cells);
      this.lineClues.push(p.rowClues[r]!);
    }
    for (let c = 0; c < p.width; c++) {
      const cells = new Int32Array(p.height);
      for (let r = 0; r < p.height; r++) cells[r] = r * p.width + c;
      this.lineCells.push(cells);
      this.lineClues.push(p.colClues[c]!);
    }
  }

  // Propagate forced cells to a fixed point, starting from the given lines
  // (default: all). Returns false on contradiction.
  propagate(seedLines?: number[]): boolean {
    const H = this.p.height;
    const inQueue = new Uint8Array(this.lineCells.length);
    const queue: number[] = [];
    const push = (li: number) => { if (!inQueue[li]) { inQueue[li] = 1; queue.push(li); } };
    if (seedLines) for (const li of seedLines) push(li);
    else for (let li = 0; li < this.lineCells.length; li++) push(li);
    const scratch = new Int8Array(Math.max(this.p.width, this.p.height));
    while (queue.length > 0) {
      const li = queue.pop()!;
      inQueue[li] = 0;
      const cells = this.lineCells[li]!;
      const line = scratch.subarray(0, cells.length);
      for (let j = 0; j < cells.length; j++) line[j] = this.grid[cells[j]!]!;
      const solved = solveLine(line, this.lineClues[li]!);
      if (solved === null) return false;
      for (let j = 0; j < cells.length; j++) {
        const idx = cells[j]!;
        const v = solved[j]!;
        if (v !== UNKNOWN && this.grid[idx] === UNKNOWN) {
          this.grid[idx] = v;
          // Enqueue the crossing line.
          if (li < H) push(H + (idx % this.p.width));
          else push(Math.floor(idx / this.p.width));
        }
      }
      if (workLeft < 0) return true; // budget spent; caller decides
    }
    return true;
  }

  unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  // Placement counts for every line plus, per cell, the fraction of its
  // row's and column's placements in which it is filled.
  lineStats(): { totals: Float64Array; fillFrac: Float64Array } {
    const { width, height } = this.p;
    const totals = new Float64Array(this.lineCells.length);
    const fillFrac = new Float64Array(this.grid.length);
    const scratch = new Int8Array(Math.max(width, height));
    for (let li = 0; li < this.lineCells.length; li++) {
      const cells = this.lineCells[li]!;
      const line = scratch.subarray(0, cells.length);
      for (let j = 0; j < cells.length; j++) line[j] = this.grid[cells[j]!]!;
      const { total, filled } = countLine(line, this.lineClues[li]!);
      totals[li] = total;
      for (let j = 0; j < cells.length; j++) {
        fillFrac[cells[j]!] += total > 0 ? filled[j]! / total : 0;
      }
    }
    for (let i = 0; i < fillFrac.length; i++) fillFrac[i] = fillFrac[i]! / 2;
    return { totals, fillFrac };
  }

  // Unknown cells ordered by fewest combined row/column placements first
  // (log-sum, ties by index), with the fill fraction of each for value
  // ordering. Fully deterministic.
  orderedByCounts(): { cells: number[]; fillFrac: Float64Array } {
    const { width, height } = this.p;
    const { totals, fillFrac } = this.lineStats();
    const cells: number[] = [];
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) cells.push(i);
    const score = (i: number) =>
      Math.log(Math.max(1, totals[Math.floor(i / width)]!)) + Math.log(Math.max(1, totals[height + (i % width)]!));
    cells.sort((a, b) => score(a) - score(b) || a - b);
    return { cells, fillFrac };
  }

  // Try setting cell idx to value v on a copy and propagate. Returns the
  // resulting grid, or null on contradiction.
  trySet(idx: number, v: number): Int8Array | null {
    const saved = this.grid;
    this.grid = saved.slice();
    this.grid[idx] = v;
    const H = this.p.height;
    const ok = this.propagate([Math.floor(idx / this.p.width), H + (idx % this.p.width)]);
    const result = ok ? this.grid : null;
    this.grid = saved;
    return result;
  }

  // One probing pass over the given unknown cells. Applies every forced cell
  // found (contradiction forces, and cells both branches agree on).
  // Returns the number of cells newly set, or -1 if applying them (or the
  // grid itself) is contradictory.
  probe(cells: number[]): number {
    let applied = 0;
    for (const idx of cells) {
      if (workLeft < 0) break;
      if (this.grid[idx] !== UNKNOWN) continue;
      const gF = this.trySet(idx, FILLED);
      if (gF === null) {
        this.grid[idx] = EMPTY;
        applied++;
        if (!this.propagate([Math.floor(idx / this.p.width), this.p.height + (idx % this.p.width)])) return -1;
        continue;
      }
      const gE = this.trySet(idx, EMPTY);
      if (gE === null) {
        this.grid[idx] = FILLED;
        applied++;
        if (!this.propagate([Math.floor(idx / this.p.width), this.p.height + (idx % this.p.width)])) return -1;
        continue;
      }
      // Both branches consistent: any cell set to the same value in both is
      // forced. Apply those, then re-propagate once.
      let any = false;
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          this.grid[i] = gF[i]!;
          applied++;
          any = true;
        }
      }
      if (any && !this.propagate()) return -1;
    }
    return applied;
  }

  // Depth-first search with propagation. On success this.grid holds a full
  // solution. Returns false when the subtree is exhausted or budget is spent.
  // Static cell order by combined row/column placement counts, computed
  // once before search. Recomputing placement counts at every node is too
  // expensive; the static order stays informative as the grid fills.
  cellOrder: number[] = [];
  computeStaticOrder(): void {
    this.cellOrder = this.orderedByCounts().cells;
  }

  // Unknown cells in static most-constrained-first order.
  orderedStatic(): number[] {
    const out: number[] = [];
    for (const c of this.cellOrder) if (this.grid[c] === UNKNOWN) out.push(c);
    return out;
  }

  // Fraction of placements of the cell's row and column (current grid) in
  // which the cell is filled, averaged. Used for branch value ordering.
  fillFraction(idx: number): number {
    const { width, height } = this.p;
    const r = Math.floor(idx / width);
    const c = idx % width;
    let sum = 0;
    let cnt = 0;
    for (const li of [r, height + c]) {
      const cells = this.lineCells[li]!;
      const line = new Int8Array(cells.length);
      let pos = -1;
      for (let j = 0; j < cells.length; j++) {
        line[j] = this.grid[cells[j]!]!;
        if (cells[j] === idx) pos = j;
      }
      const { total, filled } = countLine(line, this.lineClues[li]!);
      if (total > 0 && pos >= 0) { sum += filled[pos]! / total; cnt++; }
    }
    return cnt > 0 ? sum / cnt : 0.5;
  }

  // Depth-first search with propagation and limited probing at every node:
  // probing the most constrained unknown cells often ignites a cascade of
  // forced cells once a few guesses have tightened the grid.
  search(): boolean {
    if (workLeft < 0) return false;
    while (true) {
      const before = this.unknownCount();
      if (before === 0) return true;
      const probeCap = before > 2000 ? 60 : before > 800 ? 150 : 400;
      const applied = this.probe(this.orderedStatic().slice(0, probeCap));
      if (applied < 0) return false;
      if (this.unknownCount() >= before || workLeft < 0) break;
    }
    let idx = -1;
    for (const c of this.cellOrder) if (this.grid[c] === UNKNOWN) { idx = c; break; }
    if (idx < 0) return true;
    const saved = this.grid;
    const values = this.fillFraction(idx) >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of values) {
      this.grid = saved.slice();
      this.grid[idx] = v;
      const H = this.p.height;
      if (this.propagate([Math.floor(idx / this.p.width), H + (idx % this.p.width)]) && this.search()) {
        return true;
      }
      if (workLeft < 0) { this.grid = saved; return false; }
    }
    this.grid = saved;
    return false;
  }

  solve(): boolean {
    if (!this.propagate()) return false;
    // Root probing passes (most constrained cells first) while they keep
    // forcing cells: cheap ignition for puzzles tight enough to cascade.
    while (workLeft >= 0 && this.unknownCount() > 0) {
      const before = this.unknownCount();
      const applied = this.probe(this.orderedByCounts().cells.slice(0, 600));
      if (applied < 0) return false;
      if (this.unknownCount() >= before) break;
    }
    if (this.unknownCount() === 0) return true;
    this.computeStaticOrder();
    return this.search();
  }

  render(): string {
    const { width, height } = this.p;
    const rows: string[] = [];
    for (let r = 0; r < height; r++) {
      let line = '';
      for (let c = 0; c < width; c++) line += this.grid[r * width + c] === FILLED ? '#' : '.';
      rows.push(line);
    }
    return rows.join('\n') + '\n';
  }
}

function main(): void {
  const ids = readdirSync(IN_DIR).sort();
  // Read every puzzle first so the work budget can be split by area.
  const puzzles = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8')),
  }));
  const totalArea = puzzles.reduce((s, x) => s + x.puzzle.width * x.puzzle.height, 0);
  // Total deterministic work budget for the whole set, calibrated so the
  // slowest local run stays well inside the 60 s wall (see README).
  const TOTAL_WORK = 900_000_000;
  // Solve smallest first; each instance's budget is its area share of the
  // work remaining, so cheap instances leave more for the large ones.
  const ordered = [...puzzles].sort(
    (a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height || (a.id < b.id ? -1 : 1),
  );
  let remainingWork = TOTAL_WORK;
  let remainingArea = totalArea;
  for (const { id, puzzle } of ordered) {
    const area = puzzle.width * puzzle.height;
    workLeft = Math.floor((remainingWork * area) / remainingArea);
    remainingArea -= area;
    const workStart = workLeft;
    const solver = new Solver(puzzle);
    try {
      solver.solve();
    } catch {
      // Render whatever partial grid exists (well-formed either way).
    }
    remainingWork -= workStart - Math.max(workLeft, 0);
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), solver.render());
  }
}

main();
