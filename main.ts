// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Layers, in the order solve() applies them:
//   1. Exact line solving: forward/backward placement-count tables per
//      row/column give the cells forced in every surviving placement;
//      forced cells propagate through crossing lines to a fixed point.
//   2. Probing: unknown cells (most constrained first) are tried both
//      ways under full propagation; a contradiction forces the other
//      value, and cells both branches agree on are forced too. This
//      alone finishes the small and medium tiers.
//   3. Belief propagation + decimation (the 60-70 tier): each line is a
//      factor, each cell a variable in exactly two factors. Weighted
//      placement DP passes messages between rows and columns until the
//      per-cell marginals sharpen; then the most biased cells are fixed
//      in batches, exact propagation runs after each batch, and BP
//      refreshes (warm-started) on what remains.
//   4. Depth-first search with propagation and limited probing at every
//      node, branching on the most biased / most constrained cell,
//      majority value first; whole-line branching when a line has few
//      placements left. This finishes whatever decimation leaves, and
//      is the fallback if decimation ever contradicts.
// A deterministic work counter (DP steps) budgets everything; the clock
// is never read, so two runs write identical bytes. Every instance
// always gets a well-formed solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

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

// ---------------------------------------------------------------------------
// Line placement DP. Tables over (i, b), i = cells consumed, b = blocks
// placed: F = prefix ends empty, G = prefix ends with block b-1,
// R = suffix from i holds blocks b.. with empty boundary before i,
// S = suffix from i holds blocks b.. with block b starting at i.
// Entries are placement counts (capped); zero means impossible.
// ---------------------------------------------------------------------------

const CAP = 1e15;

let tF = new Float64Array(0);
let tG = new Float64Array(0);
let tR = new Float64Array(0);
let tS = new Float64Array(0);
let prefE = new Int32Array(0);
let diff = new Float64Array(0);
let lineOut = new Int8Array(0);
let fillOut = new Float64Array(0);

interface LineInfo {
  forced: Int8Array | null;
  count: number;
  filled: Float64Array;
}

function ensureBuffers(n: number, k: number): void {
  const size = (n + 1) * (k + 1);
  if (tF.length < size) {
    tF = new Float64Array(size);
    tG = new Float64Array(size);
    tR = new Float64Array(size);
    tS = new Float64Array(size);
  }
  if (prefE.length < n + 1) {
    prefE = new Int32Array(n + 1);
    diff = new Float64Array(n + 1);
    lineOut = new Int8Array(n);
    fillOut = new Float64Array(n);
  }
}

function forwardCounts(cells: Int8Array, blocks: number[]): number {
  const n = cells.length;
  const k = blocks.length;
  const W = k + 1;
  ensureBuffers(n, k);
  const size = (n + 1) * W;
  tF.fill(0, 0, size);
  tG.fill(0, 0, size);
  for (let j = 0; j < n; j++) prefE[j + 1] = prefE[j]! + (cells[j] === EMPTY ? 1 : 0);
  tF[0] = 1;
  for (let i = 1; i <= n; i++) {
    const iW = i * W;
    for (let b = 1; b <= k; b++) {
      const L = blocks[b - 1]!;
      const s = i - L;
      if (s >= 0 && prefE[s + L]! - prefE[s]! === 0) tG[iW + b] = tF[s * W + b - 1]!;
    }
    if (cells[i - 1] !== FILLED) {
      const pW = (i - 1) * W;
      for (let b = 0; b <= k; b++) {
        const v = tF[pW + b]! + tG[pW + b]!;
        tF[iW + b] = v > CAP ? CAP : v;
      }
    }
  }
  workLeft -= n * W;
  const total = tF[n * W + k]! + tG[n * W + k]!;
  return total > CAP ? CAP : total;
}

function countLine(cells: Int8Array, blocks: number[]): number {
  return forwardCounts(cells, blocks);
}

function analyzeLine(cells: Int8Array, blocks: number[]): LineInfo {
  const n = cells.length;
  const k = blocks.length;
  const W = k + 1;
  const total = forwardCounts(cells, blocks);
  if (total === 0) return { forced: null, count: 0, filled: fillOut.subarray(0, n) };
  const size = (n + 1) * W;
  tR.fill(0, 0, size);
  tS.fill(0, 0, size);
  tR[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const iW = i * W;
    for (let b = 0; b < k; b++) {
      const L = blocks[b]!;
      if (i + L <= n && prefE[i + L]! - prefE[i]! === 0) {
        tS[iW + b] = i + L === n
          ? (b + 1 === k ? 1 : 0)
          : (cells[i + L] !== FILLED ? tR[(i + L + 1) * W + b + 1]! : 0);
      }
    }
    const nW = (i + 1) * W;
    const notFilled = cells[i] !== FILLED;
    for (let b = 0; b <= k; b++) {
      const v = tS[iW + b]! + (notFilled ? tR[nW + b]! : 0);
      tR[iW + b] = v > CAP ? CAP : v;
    }
  }
  workLeft -= n * W;

  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = blocks[b]!;
    for (let s = 0; s + L <= n; s++) {
      const pre = tF[s * W + b]!;
      if (pre === 0 || prefE[s + L]! - prefE[s]! !== 0) continue;
      const suf = s + L === n
        ? (b + 1 === k ? 1 : 0)
        : (cells[s + L] !== FILLED ? tR[(s + L + 1) * W + b + 1]! : 0);
      if (suf === 0) continue;
      const w = Math.min(CAP, pre * suf);
      diff[s] = diff[s]! + w;
      diff[s + L] = diff[s + L]! - w;
    }
  }
  const filled = fillOut.subarray(0, n);
  let run = 0;
  for (let j = 0; j < n; j++) { run += diff[j]!; filled[j] = run; }

  const out = lineOut.subarray(0, n);
  for (let j = 0; j < n; j++) {
    const canF = filled[j]! > 0;
    let canE = false;
    if (cells[j] !== FILLED) {
      const jW = j * W;
      const nW = (j + 1) * W;
      for (let b = 0; b <= k; b++) {
        if ((tF[jW + b]! + tG[jW + b]!) > 0 && tR[nW + b]! > 0) { canE = true; break; }
      }
    }
    if (canF && !canE) out[j] = FILLED;
    else if (canE && !canF) out[j] = EMPTY;
    else if (!canF && !canE) return { forced: null, count: 0, filled };
    else out[j] = UNKNOWN;
  }
  return { forced: out.slice(), count: total, filled: filled.slice() };
}

// Weighted variant for belief propagation: wF/wE are per-cell weights
// (incoming messages). Returns total weight Z and per-cell filled weight.
function weightedLine(wF: Float64Array, wE: Float64Array, blocks: number[]): { Z: number; filledW: Float64Array } | null {
  const n = wF.length;
  const k = blocks.length;
  const W = k + 1;
  ensureBuffers(n, k);
  const size = (n + 1) * W;
  tF.fill(0, 0, size);
  tG.fill(0, 0, size);
  tR.fill(0, 0, size);
  tS.fill(0, 0, size);
  const prefProd = new Float64Array(n + 1).fill(1);
  const prefZero = new Int32Array(n + 1);
  for (let j = 0; j < n; j++) {
    prefProd[j + 1] = prefProd[j]! * (wF[j] === 0 ? 1 : wF[j]!);
    prefZero[j + 1] = prefZero[j]! + (wF[j] === 0 ? 1 : 0);
  }
  const blockW = (s: number, L: number) => (prefZero[s + L]! - prefZero[s]! === 0 ? prefProd[s + L]! / prefProd[s]! : 0);
  tF[0] = 1;
  for (let i = 1; i <= n; i++) {
    const iW = i * W;
    for (let b = 1; b <= k; b++) {
      const L = blocks[b - 1]!;
      const s = i - L;
      if (s >= 0) tG[iW + b] = tF[s * W + b - 1]! * blockW(s, L);
    }
    const pW = (i - 1) * W;
    for (let b = 0; b <= k; b++) tF[iW + b] = (tF[pW + b]! + tG[pW + b]!) * wE[i - 1]!;
  }
  const Z = tF[n * W + k]! + tG[n * W + k]!;
  workLeft -= n * W;
  if (Z === 0) return null;
  tR[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const iW = i * W;
    for (let b = 0; b < k; b++) {
      const L = blocks[b]!;
      if (i + L <= n) {
        tS[iW + b] = blockW(i, L) * (i + L === n ? (b + 1 === k ? 1 : 0) : wE[i + L]! * tR[(i + L + 1) * W + b + 1]!);
      }
    }
    const nW = (i + 1) * W;
    for (let b = 0; b <= k; b++) tR[iW + b] = tS[iW + b]! + wE[i]! * tR[nW + b]!;
  }
  workLeft -= n * W;
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = blocks[b]!;
    for (let s = 0; s + L <= n; s++) {
      const pre = tF[s * W + b]!;
      if (pre === 0) continue;
      const bw = blockW(s, L);
      if (bw === 0) continue;
      const suf = s + L === n ? (b + 1 === k ? 1 : 0) : wE[s + L]! * tR[(s + L + 1) * W + b + 1]!;
      if (suf === 0) continue;
      const w = pre * bw * suf;
      diff[s] = diff[s]! + w;
      diff[s + L] = diff[s + L]! - w;
    }
  }
  const filledW = new Float64Array(n);
  let run = 0;
  for (let j = 0; j < n; j++) { run += diff[j]!; filledW[j] = run; }
  return { Z, filledW };
}

// Enumerate every placement of a line consistent with known cells.
function enumerateLine(cells: Int8Array, blocks: number[], cap: number): Int8Array[] {
  const n = cells.length;
  const k = blocks.length;
  const results: Int8Array[] = [];
  const cur = new Int8Array(n);
  const suffixMin = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) suffixMin[b] = blocks[b]! + (b + 1 < k ? 1 + suffixMin[b + 1]! : 0);

  const rec = (pos: number, b: number, r: number): void => {
    if (results.length >= cap) return;
    if (pos === n) {
      if (b === k && r === 0) results.push(cur.slice());
      else if (b === k - 1 && r === blocks[b]!) results.push(cur.slice());
      return;
    }
    const cell = cells[pos]!;
    const need = r > 0 ? blocks[b]! - r + (b + 1 < k ? 1 + suffixMin[b + 1]! : 0) : suffixMin[b]!;
    if (need > n - pos) return;
    if (cell !== EMPTY && b < k && r < blocks[b]!) {
      cur[pos] = FILLED;
      rec(pos + 1, b, r + 1);
    }
    if (cell !== FILLED) {
      if (r === 0) {
        cur[pos] = EMPTY;
        rec(pos + 1, b, 0);
      } else if (r === blocks[b]!) {
        cur[pos] = EMPTY;
        rec(pos + 1, b + 1, 0);
      }
    }
  };
  rec(0, 0, 0);
  return results;
}

// ---------------------------------------------------------------------------

class Solver {
  p: Puzzle;
  grid: Int8Array;
  lineCells: Int32Array[];
  lineClues: number[][];
  lineCount: Float64Array;
  lineDirty: Uint8Array;
  marginal: Float64Array | null = null;
  bpRowMsg: Float64Array | null = null;
  bpColMsg: Float64Array | null = null;
  nodes = 0;
  nodeLimit = Infinity;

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
    this.lineCount = new Float64Array(this.lineCells.length).fill(-1);
    this.lineDirty = new Uint8Array(this.lineCells.length).fill(1);
  }

  lineView(li: number, scratch: Int8Array): Int8Array {
    const cells = this.lineCells[li]!;
    const view = scratch.subarray(0, cells.length);
    for (let j = 0; j < cells.length; j++) view[j] = this.grid[cells[j]!]!;
    return view;
  }

  crossOf(li: number, idx: number): number {
    return li < this.p.height ? this.p.height + (idx % this.p.width) : Math.floor(idx / this.p.width);
  }

  propagate(seedLines?: number[]): boolean {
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
      const info = analyzeLine(this.lineView(li, scratch), this.lineClues[li]!);
      if (info.forced === null) return false;
      this.lineCount[li] = info.count;
      this.lineDirty[li] = 0;
      for (let j = 0; j < cells.length; j++) {
        const idx = cells[j]!;
        const v = info.forced[j]!;
        if (v !== UNKNOWN && this.grid[idx] === UNKNOWN) {
          this.grid[idx] = v;
          const cross = this.crossOf(li, idx);
          this.lineDirty[cross] = 1;
          push(cross);
        }
      }
      if (workLeft < 0) return true;
    }
    return true;
  }

  unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  pickLine(): [number, number] {
    const scratch = new Int8Array(Math.max(this.p.width, this.p.height));
    let bestLine = -1;
    let bestCount = Infinity;
    for (let li = 0; li < this.lineCells.length; li++) {
      const cells = this.lineCells[li]!;
      let hasUnknown = false;
      for (let j = 0; j < cells.length; j++) if (this.grid[cells[j]!] === UNKNOWN) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      let c: number;
      if (this.lineDirty[li] || this.lineCount[li]! < 0) {
        c = countLine(this.lineView(li, scratch), this.lineClues[li]!);
        this.lineCount[li] = c;
        this.lineDirty[li] = 0;
      } else {
        c = this.lineCount[li]!;
      }
      if (c === 0) return [-2, 0];
      if (c < bestCount) {
        bestCount = c;
        bestLine = li;
        if (bestCount <= 2) break;
      }
      if (workLeft < 0) break;
    }
    return [bestLine, bestCount];
  }

  orderedCells(): number[] {
    const { width, height } = this.p;
    const cells: number[] = [];
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) cells.push(i);
    if (this.marginal) {
      const m = this.marginal;
      cells.sort((a, b) => Math.abs(m[b]! - 0.5) - Math.abs(m[a]! - 0.5) || a - b);
      return cells;
    }
    this.pickLine();
    const score = (i: number) =>
      Math.log(Math.max(1, this.lineCount[Math.floor(i / width)]!)) +
      Math.log(Math.max(1, this.lineCount[height + (i % width)]!));
    cells.sort((a, b) => score(a) - score(b) || a - b);
    return cells;
  }

  tryCell(idx: number, v: number): Int8Array | null {
    const savedGrid = this.grid;
    const savedCount = this.lineCount.slice();
    const savedDirty = this.lineDirty.slice();
    this.grid = savedGrid.slice();
    this.grid[idx] = v;
    const H = this.p.height;
    const r = Math.floor(idx / this.p.width);
    const c = H + (idx % this.p.width);
    this.lineDirty[r] = 1;
    this.lineDirty[c] = 1;
    const ok = this.propagate([r, c]);
    const result = ok ? this.grid : null;
    this.grid = savedGrid;
    this.lineCount.set(savedCount);
    this.lineDirty.set(savedDirty);
    return result;
  }

  setCell(idx: number, v: number): boolean {
    this.grid[idx] = v;
    const H = this.p.height;
    const r = Math.floor(idx / this.p.width);
    const c = H + (idx % this.p.width);
    this.lineDirty[r] = 1;
    this.lineDirty[c] = 1;
    return this.propagate([r, c]);
  }

  probe(cells: number[]): number {
    let applied = 0;
    for (const idx of cells) {
      if (workLeft < 0) break;
      if (this.grid[idx] !== UNKNOWN) continue;
      const gF = this.tryCell(idx, FILLED);
      if (gF === null) {
        if (!this.setCell(idx, EMPTY)) return -1;
        applied++;
        continue;
      }
      const gE = this.tryCell(idx, EMPTY);
      if (gE === null) {
        if (!this.setCell(idx, FILLED)) return -1;
        applied++;
        continue;
      }
      let any = false;
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          this.grid[i] = gF[i]!;
          applied++;
          any = true;
        }
      }
      if (any) {
        this.lineDirty.fill(1);
        if (!this.propagate()) return -1;
      }
    }
    return applied;
  }

  // Belief propagation: rows and columns exchange messages through cells.
  // Warm-started across calls. Sets this.marginal (P(filled) per cell).
  computeMarginals(rounds: number, damping: number): boolean {
    const { width, height } = this.p;
    const N = width * height;
    if (!this.bpRowMsg) {
      this.bpRowMsg = new Float64Array(N).fill(0.5);
      this.bpColMsg = new Float64Array(N).fill(0.5);
    }
    const rowMsgF = this.bpRowMsg;
    const colMsgF = this.bpColMsg!;
    const wF = new Float64Array(Math.max(width, height));
    const wE = new Float64Array(Math.max(width, height));
    for (let round = 0; round < rounds; round++) {
      for (let r = 0; r < height; r++) {
        for (let c = 0; c < width; c++) {
          const i = r * width + c;
          if (this.grid[i] === FILLED) { wF[c] = 1; wE[c] = 0; }
          else if (this.grid[i] === EMPTY) { wF[c] = 0; wE[c] = 1; }
          else { wF[c] = colMsgF[i]!; wE[c] = 1 - colMsgF[i]!; }
        }
        const res = weightedLine(wF.subarray(0, width), wE.subarray(0, width), this.p.rowClues[r]!);
        if (!res) return false;
        for (let c = 0; c < width; c++) {
          const i = r * width + c;
          if (this.grid[i] !== UNKNOWN) continue;
          const mF = wF[c]! > 0 ? res.filledW[c]! / wF[c]! : 0;
          const mE = wE[c]! > 0 ? (res.Z - res.filledW[c]!) / wE[c]! : 0;
          const tot = mF + mE;
          const pF = tot > 0 ? mF / tot : 0.5;
          rowMsgF[i] = damping * rowMsgF[i]! + (1 - damping) * pF;
        }
      }
      for (let c = 0; c < width; c++) {
        for (let r = 0; r < height; r++) {
          const i = r * width + c;
          if (this.grid[i] === FILLED) { wF[r] = 1; wE[r] = 0; }
          else if (this.grid[i] === EMPTY) { wF[r] = 0; wE[r] = 1; }
          else { wF[r] = rowMsgF[i]!; wE[r] = 1 - rowMsgF[i]!; }
        }
        const res = weightedLine(wF.subarray(0, height), wE.subarray(0, height), this.p.colClues[c]!);
        if (!res) return false;
        for (let r = 0; r < height; r++) {
          const i = r * width + c;
          if (this.grid[i] !== UNKNOWN) continue;
          const mF = wF[r]! > 0 ? res.filledW[r]! / wF[r]! : 0;
          const mE = wE[r]! > 0 ? (res.Z - res.filledW[r]!) / wE[r]! : 0;
          const tot = mF + mE;
          const pF = tot > 0 ? mF / tot : 0.5;
          colMsgF[i] = damping * colMsgF[i]! + (1 - damping) * pF;
        }
      }
      if (workLeft < 0) return false;
    }
    const m = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      if (this.grid[i] === FILLED) { m[i] = 1; continue; }
      if (this.grid[i] === EMPTY) { m[i] = 0; continue; }
      const a = rowMsgF[i]! * colMsgF[i]!;
      const b = (1 - rowMsgF[i]!) * (1 - colMsgF[i]!);
      m[i] = a + b > 0 ? a / (a + b) : 0.5;
    }
    this.marginal = m;
    return true;
  }

  search(): boolean {
    if (workLeft < 0) return false;
    if (++this.nodes > this.nodeLimit) return false;
    if (this.unknownCount() === 0) return true;
    // Refresh BP marginals periodically so branching order tracks the
    // current partial grid instead of the root state.
    if (this.marginal && this.nodes % 250 === 0) {
      this.computeMarginals(6, 0.3);
    }
    {
      const before = this.unknownCount();
      if (before <= 2000) {
        const cap = before > 800 ? 100 : 300;
        const applied = this.probe(this.orderedCells().slice(0, cap));
        if (applied < 0) return false;
        if (this.unknownCount() === 0) return true;
        if (workLeft < 0) return false;
      }
    }
    const [bestLine, bestCount] = this.pickLine();
    if (bestLine === -2) return false;
    if (bestLine < 0) return true;
    const H = this.p.height;
    const saved = this.grid;
    const savedCount = this.lineCount.slice();
    const savedDirty = this.lineDirty.slice();
    const restore = () => {
      this.grid = saved;
      this.lineCount.set(savedCount);
      this.lineDirty.set(savedDirty);
    };
    const branchFrom = () => {
      this.grid = saved.slice();
      this.lineCount.set(savedCount);
      this.lineDirty.set(savedDirty);
    };

    if (bestCount > 256) {
      const idx = this.orderedCells()[0]!;
      let frac: number;
      if (this.marginal) {
        frac = this.marginal[idx]!;
      } else {
        const scratch = new Int8Array(Math.max(this.p.width, this.p.height));
        let fracSum = 0;
        let fracN = 0;
        for (const li of [Math.floor(idx / this.p.width), H + (idx % this.p.width)]) {
          const info = analyzeLine(this.lineView(li, scratch), this.lineClues[li]!);
          if (info.forced === null) return false;
          const cells = this.lineCells[li]!;
          for (let j = 0; j < cells.length; j++) {
            if (cells[j] === idx && info.count > 0) { fracSum += info.filled[j]! / info.count; fracN++; }
          }
        }
        frac = fracN > 0 ? fracSum / fracN : 0.5;
      }
      const first = frac >= 0.5 ? FILLED : EMPTY;
      for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
        branchFrom();
        this.grid[idx] = v;
        const r = Math.floor(idx / this.p.width);
        const c = H + (idx % this.p.width);
        this.lineDirty[r] = 1;
        this.lineDirty[c] = 1;
        if (this.propagate([r, c]) && this.search()) return true;
        if (workLeft < 0) { restore(); return false; }
      }
      restore();
      return false;
    }

    const scratch = new Int8Array(Math.max(this.p.width, this.p.height));
    const cells = this.lineCells[bestLine]!;
    const placements = enumerateLine(this.lineView(bestLine, scratch), this.lineClues[bestLine]!, 1024);
    for (const placement of placements) {
      branchFrom();
      const touched: number[] = [bestLine];
      for (let j = 0; j < cells.length; j++) {
        const idx = cells[j]!;
        if (this.grid[idx] === UNKNOWN) {
          this.grid[idx] = placement[j]!;
          const cross = this.crossOf(bestLine, idx);
          this.lineDirty[cross] = 1;
          touched.push(cross);
        }
      }
      this.lineDirty[bestLine] = 1;
      if (this.propagate(touched) && this.search()) return true;
      if (workLeft < 0) { restore(); return false; }
    }
    restore();
    return false;
  }

  solve(): boolean {
    if (!this.propagate()) return false;
    // Root probing: finishes the small/medium tiers outright.
    while (workLeft >= 0 && this.unknownCount() > 0) {
      const before = this.unknownCount();
      const cap = before > 2000 ? 150 : 800;
      const applied = this.probe(this.orderedCells().slice(0, cap));
      if (applied < 0) return false;
      if (this.unknownCount() >= before) break;
    }
    if (this.unknownCount() === 0) return true;

    // BP + decimation for the loose large tier. Two attempts with
    // different damping/batch sizes; DFS finishes or takes over.
    const rootGrid = this.grid.slice();
    const rootCount = this.lineCount.slice();
    const rootDirty = this.lineDirty.slice();
    const attempts: [number, number][] = [[0.3, 25], [0.5, 10], [0.3, 5], [0.7, 25], [0.1, 25], [0.5, 50]];
    for (const [damping, batchSize] of attempts) {
      if (workLeft < 0) break;
      this.grid = rootGrid.slice();
      this.lineCount.set(rootCount);
      this.lineDirty.set(rootDirty);
      this.bpRowMsg = null;
      this.bpColMsg = null;
      this.marginal = null;
      if (!this.computeMarginals(40, damping)) continue;
      // Decimate in batches, keeping a snapshot before each batch so a
      // wrong batch can be popped and retried cell by cell.
      const snaps: { grid: Int8Array; count: Float64Array; dirty: Uint8Array }[] = [];
      while (workLeft >= 0 && this.unknownCount() > 0) {
        const effBatch = this.unknownCount() < 200 ? Math.min(batchSize, 5) : batchSize;
        const batch = this.orderedCells().slice(0, effBatch);
        snaps.push({ grid: this.grid.slice(), count: this.lineCount.slice(), dirty: this.lineDirty.slice() });
        const touched: number[] = [];
        for (const idx of batch) {
          this.grid[idx] = this.marginal![idx]! >= 0.5 ? FILLED : EMPTY;
          const r = Math.floor(idx / this.p.width);
          const c = this.p.height + (idx % this.p.width);
          this.lineDirty[r] = 1;
          this.lineDirty[c] = 1;
          touched.push(r, c);
        }
        if (!this.propagate(touched)) {
          const s = snaps.pop()!;
          this.grid = s.grid;
          this.lineCount.set(s.count);
          this.lineDirty.set(s.dirty);
          break;
        }
        if (this.unknownCount() === 0) return true;
        if (!this.computeMarginals(6, damping)) break;
      }
      if (this.unknownCount() === 0) return true;
      // DFS from the decimated state; if it proves doomed, pop batches
      // one at a time and retry, each try node-capped.
      for (;;) {
        if (workLeft < 0) break;
        this.nodeLimit = this.nodes + 3000;
        const ok = this.search();
        this.nodeLimit = Infinity;
        if (ok) return true;
        if (snaps.length === 0) break;
        const s = snaps.pop()!;
        this.grid = s.grid;
        this.lineCount.set(s.count);
        this.lineDirty.set(s.dirty);
        if (!this.computeMarginals(6, damping)) break;
      }
    }

    // Last resort: plain DFS + probing from the root state.
    this.grid = rootGrid.slice();
    this.lineCount.set(rootCount);
    this.lineDirty.set(rootDirty);
    this.marginal = null;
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
  const puzzles = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8')),
  }));
  const TOTAL_WORK = 850_000_000;
  // Largest first: their savings flow to the other large instances.
  const ordered = [...puzzles].sort(
    (a, b) => b.puzzle.width * b.puzzle.height - a.puzzle.width * a.puzzle.height || (a.id < b.id ? -1 : 1),
  );
  let remainingWork = TOTAL_WORK;
  const runPass = (list: typeof ordered): typeof ordered => {
    let remainingArea = list.reduce((s, x) => s + x.puzzle.width * x.puzzle.height, 0);
    const failed: typeof ordered = [];
    for (const { id, puzzle } of list) {
      const area = puzzle.width * puzzle.height;
      workLeft = Math.floor((remainingWork * area) / remainingArea);
      remainingArea -= area;
      const workStart = workLeft;
      const solver = new Solver(puzzle);
      let solved = false;
      try {
        solved = solver.solve();
      } catch {
        // Render whatever partial grid exists (well-formed either way).
      }
      remainingWork -= workStart - Math.max(workLeft, 0);
      mkdirSync(join(OUT_DIR, id), { recursive: true });
      writeFileSync(join(OUT_DIR, id, 'solution.txt'), solver.render());
      if (!solved) failed.push({ id, puzzle });
    }
    return failed;
  };
  // Second pass: instances that ran out of budget retry with whatever
  // the solved ones left unused.
  const failed = runPass(ordered);
  if (failed.length > 0 && remainingWork > 0) runPass(failed);
}

main();
