// Nonogram solver entry for make.fun competition nonogram-solver-01-run-20261202.
//
// Strategy: exact DP line solving to a fixpoint, focused probing of the most
// constrained line, and depth-first search branching over whole line placements
// (falling back to single-cell branching when a line has too many placements).
// All decisions are driven by a fixed work budget counted in line solves, never
// by the wall clock, so two runs on the same input write the same bytes.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column
//         clues; an empty clue is written "0").
// Output: /output/<id>/solution.txt (H lines of exactly W '#' / '.' cells).
//
// Node 22 runs `node main.ts` from the repository root. No dependencies, no
// installs, no network, no randomness, no wall-clock use.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving.
//
// solveLine(line, clue, out) decides, for one line (cells UNKNOWN / FILLED /
// EMPTY) against its block lengths, which cells every consistent placement
// agrees on. It writes the forced value of each cell into out (leaving a cell
// UNKNOWN when placements disagree) and returns true, or false when no
// placement of the blocks fits the cells already set (a contradiction).
//
// Method: forward / backward dynamic programming. fwd[j][i] says blocks
// 0..j-1 fit in the first i cells; bwd[j][i] says blocks j..k-1 fit in cells
// i..L. A cell can be empty when some split of the blocks puts none of them
// on it; it can be filled when some block has a legal start covering it.
// A difference array marks every cell some legal block placement covers.
// Cost is O(k * L) with small constants.

// Line-solver scratch, allocated once and reused by every solveLine call.
// solveLine is never re-entered (all calls are sequential), so a single set
// of buffers is safe and avoids millions of small allocations in the hot loop.
let scratchPreE = new Int32Array(0);
let scratchPreF = new Int32Array(0);
let scratchFwd = new Uint8Array(0);
let scratchBwd = new Uint8Array(0);
let scratchCanE = new Uint8Array(0);
let scratchDiff = new Int32Array(0);
let scratchCapL = 0;
let scratchCapK = 0;
function ensureLineScratch(L: number, k: number): void {
  if (L <= scratchCapL && k <= scratchCapK) return;
  scratchCapL = Math.max(L, scratchCapL * 2, 128);
  scratchCapK = Math.max(k, scratchCapK * 2, 64);
  scratchPreE = new Int32Array(scratchCapL + 1);
  scratchPreF = new Int32Array(scratchCapL + 1);
  scratchFwd = new Uint8Array((scratchCapK + 1) * (scratchCapL + 1));
  scratchBwd = new Uint8Array((scratchCapK + 1) * (scratchCapL + 2));
  scratchCanE = new Uint8Array(scratchCapL);
  scratchDiff = new Int32Array(scratchCapL + 1);
}

function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  ensureLineScratch(L, k);
  const preE = scratchPreE;
  const preF = scratchPreF;
  const fwd = scratchFwd;
  const bwd = scratchBwd;
  const canE = scratchCanE;
  const diff = scratchDiff;
  // Prefix counts of EMPTY and FILLED cells, for O(1) range emptiness tests.
  // (The reused scratch's index 0 is stale from a prior call; reset it.)
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
  const noF = (a: number, b: number): boolean => preF[b] - preF[a] === 0;

  // fwd[j * W + i]: blocks 0..j-1 fit in cells [0, i).
  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  // fwd[j][0] is 0 for j>=1 (blocks cannot fit in zero cells). The loop
  // below reads it when i=1, and the reused buffer may hold a stale 1.
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      // Cell i-1 stays empty.
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      // Block j-1 ends at i, covering [i-len, i).
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) {
            if (fwd[s]) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  // bwd[j * W2 + i]: blocks j..k-1 fit in cells [i, L).
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  // bwd[j][L] is 0 for j<k (blocks remain but no cells). The loop below
  // reads it (when i or e+1 equals L), and the reused buffer may hold a
  // stale 1, so set it before the loop, not after.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      // Cell i stays empty.
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      // Block j starts at i, covering [i, i+len).
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) {
            if (bwd[k * W2 + e]) ok = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
            ok = 1;
          }
        }
      }
      bwd[base + i] = ok;
    }
  }

  // A cell can be empty when the blocks split around it. (Zero the reused
  // scratch first: stale entries would otherwise leak in from a prior call.)
  canE.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W2 + c + 1]) {
        canE[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled when a legal block placement covers it; mark all
  // such cells with a difference array over the placements.
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left = 0;
      if (j === 0) left = fwd[s] ? 1 : 0;
      else if (s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1]) left = 1;
      if (!left) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = bwd[k * W2 + e] ? 1 : 0;
      else if (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1]) right = 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (line[c] === FILLED) {
      if (!f) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (!e) return false;
      out[c] = EMPTY;
    } else {
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Whole-grid solving.
//
// A Solver holds one puzzle and a work budget counted in line solves (the
// only currency; the wall clock is never consulted, so the output is a pure
// function of the input). Propagation runs the line solver over dirty rows
// and columns until nothing moves. Probing tries both values of every unknown
// cell of the most constrained line and keeps what the trials agree on.
// Search branches over the whole placements of the most constrained line,
// which sets many cells at once, and falls back to one cell when a line has
// too many placements to enumerate.

type Status = 'solved' | 'stuck' | 'contradiction';

class Solver {
  puzzle: Puzzle;
  work = 0; // line solves spent
  budget: number; // line solves allowed
  nodes = 0; // search nodes visited
  grid: Int8Array;
  // Scratch line buffers, reused to avoid allocation in the hot loop.
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    this.budget = budget;
    this.grid = new Int8Array(puzzle.width * puzzle.height);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
  }

  /** Does the grid still hold an unknown cell? */
  private hasUnknown(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return true;
    return false;
  }

  /** Check a fully known grid against every clue. */
  private verify(): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(lineClue(this.grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col: number[] = [];
      for (let y = 0; y < H; y++) col.push(this.grid[y * W + x]);
      if (!same(lineClue(Int8Array.from(col)), cols[x])) return false;
    }
    return true;
  }

  /**
   * Propagate the line solver to a fixpoint. dirtyRows / dirtyCols name the
   * lines to (re)solve; every line they settle marks the crossing lines dirty.
   * Returns 'solved' (no unknown cell left and every clue satisfied),
   * 'contradiction' (some line has no placement), or 'stuck'.
   */
  propagate(dirtyRows: Uint8Array, dirtyCols: Uint8Array): Status {
    const { width: W, height: H } = this.puzzle;
    for (;;) {
      let moved = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        if (this.work >= this.budget) return 'stuck';
        // Detect a contradiction explicitly: solve the row into a scratch
        // buffer and check the return value before copying anything back.
        const base = y * W;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = this.grid[base + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work++;
        if (!solveLine(this.rowBuf, this.puzzle.rows[y], this.rowOut)) {
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            this.grid[base + x] = this.rowOut[x];
            dirtyCols[x] = 1;
            moved = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        if (this.work >= this.budget) return 'stuck';
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = this.grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work++;
        if (!solveLine(this.colBuf, this.puzzle.cols[x], this.colOut)) {
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            this.grid[y * W + x] = this.colOut[y];
            dirtyRows[y] = 1;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    if (!this.hasUnknown()) return this.verify() ? 'solved' : 'contradiction';
    return 'stuck';
  }

  /** All dirty: propagate the whole grid from scratch. */
  propagateAll(): Status {
    const { width: W, height: H } = this.puzzle;
    return this.propagate(new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
  }

  /** The row or column with the fewest unknown cells (> 0). */
  private mostConstrainedLine(): { isRow: boolean; index: number; unknown: number } {
    const { width: W, height: H } = this.puzzle;
    let bestUnknown = Infinity;
    let bestIsRow = true;
    let bestIndex = 0;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (this.grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestUnknown) {
        bestUnknown = n;
        bestIsRow = true;
        bestIndex = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (this.grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestUnknown) {
        bestUnknown = n;
        bestIsRow = false;
        bestIndex = x;
      }
    }
    return { isRow: bestIsRow, index: bestIndex, unknown: bestUnknown };
  }

  /** Read one line (row or column) out of the grid into a fresh array. */
  private readLine(isRow: boolean, index: number): Int8Array {
    const { width: W, height: H } = this.puzzle;
    if (isRow) return this.grid.slice(index * W, (index + 1) * W);
    const out = new Int8Array(H);
    for (let y = 0; y < H; y++) out[y] = this.grid[y * W + index];
    return out;
  }

  /** Write one line back into the grid. */
  private writeLine(isRow: boolean, index: number, line: Int8Array): void {
    const { width: W, height: H } = this.puzzle;
    if (isRow) {
      this.grid.set(line, index * W);
    } else {
      for (let y = 0; y < H; y++) this.grid[y * W + index] = line[y];
    }
  }

  /**
   * All placements of one line's blocks that agree with the cells already
   * set, as full line assignments (FILLED where a block sits, EMPTY in the
   * gaps). Returns null when there are more than `cap` of them.
   */
  private placementsOf(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    const L = line.length;
    const k = clue.length;
    const out: Int8Array[] = [];
    const cur = new Int8Array(L).fill(EMPTY);
    // place(j, pos): put block j at some start >= pos; cells before the block
    // (from pos) must not be FILLED in the current line.
    const place = (j: number, pos: number): boolean => {
      if (out.length > cap) return false;
      if (j === k) {
        // No blocks left: every remaining cell must be empty-able.
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return true;
        out.push(cur.slice());
        return true;
      }
      const len = clue[j];
      // Latest start that still leaves room for this block and the rest.
      let minTail = 0;
      for (let t = j + 1; t < k; t++) minTail += clue[t] + 1;
      const last = L - len - minTail;
      for (let s = pos; s <= last; s++) {
        // Gap [pos, s) must hold no FILLED cell.
        let ok = true;
        for (let i = pos; i < s; i++) {
          if (line[i] === FILLED) {
            ok = false;
            break;
          }
        }
        if (!ok) break; // a FILLED cell further right only blocks later starts more
        // Block cells [s, s+len) must not be EMPTY in the current line.
        for (let i = s; i < s + len; i++) {
          if (line[i] === EMPTY) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        if (!place(j + 1, s + len + 1)) return false;
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      }
      return true;
    };
    place(0, 0);
    return out.length > cap ? null : out;
  }

  /**
   * Full-grid probing, kit-style: try both values of every unknown cell and
   * keep what the trials agree on (or the whole surviving trial when the
   * other contradicts). This is the engine that cracks puzzles line solving
   * cannot touch (i005, i006): a single pass can resolve thousands of cells
   * a line probe never reaches. Returns 'solved' | 'contradiction' |
   * 'changed' | 'nochange'. Bounded by the work budget.
   */
  private probeAll(): Status | 'changed' | 'nochange' {
    const { width: W, height: H } = this.puzzle;
    let changedAny = false;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < this.grid.length; cell++) {
        if (this.grid[cell] !== UNKNOWN) continue;
        if (this.work >= this.budget) return changedAny ? 'changed' : 'nochange';
        const trialA = new Solver(this.puzzle, this.budget - this.work);
        trialA.grid = this.grid.slice();
        trialA.grid[cell] = FILLED;
        const drA = new Uint8Array(H);
        const dcA = new Uint8Array(W);
        drA[(cell / W) | 0] = 1;
        dcA[cell % W] = 1;
        const stA = trialA.propagate(drA, dcA);
        this.work += trialA.work;
        if (stA === 'solved') {
          this.grid = trialA.grid;
          return 'solved';
        }
        const trialB = new Solver(this.puzzle, this.budget - this.work);
        trialB.grid = this.grid.slice();
        trialB.grid[cell] = EMPTY;
        const drB = new Uint8Array(H);
        const dcB = new Uint8Array(W);
        drB[(cell / W) | 0] = 1;
        dcB[cell % W] = 1;
        const stB = trialB.propagate(drB, dcB);
        this.work += trialB.work;
        if (stB === 'solved' && stA === 'contradiction') {
          this.grid = trialB.grid;
          return 'solved';
        }
        if (stA === 'contradiction' && stB === 'contradiction') return 'contradiction';
        let changed = false;
        if (stA === 'contradiction') {
          // Cell must be EMPTY: adopt the whole surviving trial.
          this.grid.set(trialB.grid);
          changed = true;
        } else if (stB === 'contradiction') {
          this.grid.set(trialA.grid);
          changed = true;
        } else {
          // Both live: keep the cells they agree on, then re-propagate.
          for (let i = 0; i < this.grid.length; i++) {
            if (this.grid[i] === UNKNOWN && trialA.grid[i] !== UNKNOWN && trialA.grid[i] === trialB.grid[i]) {
              this.grid[i] = trialA.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const st2 = this.propagateAll();
            if (st2 === 'solved') return 'solved';
            if (st2 === 'contradiction') return 'contradiction';
          }
        }
        if (changed) {
          moved = true;
          changedAny = true;
        }
        if (this.work >= this.budget) return changedAny ? 'changed' : 'nochange';
      }
    }
    return changedAny ? 'changed' : 'nochange';
  }

  /**
   * Probe every unknown cell of the most constrained line, both ways, on
   * copies: a value that contradicts is ruled out, and the cells the two
   * trials agree on are set. Returns 'solved' | 'contradiction' | 'changed'
   * | 'nochange'. Bounded by the work budget.
   */
  private probeLine(): Status | 'changed' | 'nochange' {
    const line = this.mostConstrainedLine();
    const { width: W, height: H } = this.puzzle;
    const cells: number[] = [];
    if (line.isRow) {
      for (let x = 0; x < W; x++) if (this.grid[line.index * W + x] === UNKNOWN) cells.push(line.index * W + x);
    } else {
      for (let y = 0; y < H; y++) if (this.grid[y * W + line.index] === UNKNOWN) cells.push(y * W + line.index);
    }
    let changedAny = false;
    for (const cell of cells) {
      if (this.grid[cell] !== UNKNOWN) continue;
      if (this.work >= this.budget) return changedAny ? 'changed' : 'nochange';
      const results: { status: Status; grid: Int8Array }[] = [];
      for (const v of [FILLED, EMPTY]) {
        const saved = this.grid;
        const trial = new Solver(this.puzzle, this.budget - this.work);
        trial.grid = saved.slice();
        trial.grid[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
        const st = trial.propagate(dr, dc);
        this.work += trial.work;
        results.push({ status: st, grid: trial.grid });
        if (st === 'solved') {
          this.grid = trial.grid;
          return 'solved';
        }
      }
      const [a, b] = results as [{ status: Status; grid: Int8Array }, { status: Status; grid: Int8Array }];
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        // Cell must be EMPTY (b's value); adopt everything b settled.
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] === UNKNOWN && b.grid[i] !== UNKNOWN) {
            this.grid[i] = b.grid[i];
            changedAny = true;
          }
        }
        if (this.grid[cell] === UNKNOWN) {
          this.grid[cell] = EMPTY;
          changedAny = true;
        }
      } else if (b.status === 'contradiction') {
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN) {
            this.grid[i] = a.grid[i];
            changedAny = true;
          }
        }
        if (this.grid[cell] === UNKNOWN) {
          this.grid[cell] = FILLED;
          changedAny = true;
        }
      } else {
        // Both trials live: keep the cells they agree on.
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            this.grid[i] = a.grid[i];
            changedAny = true;
          }
        }
      }
      if (this.work >= this.budget) return changedAny ? 'changed' : 'nochange';
    }
    return changedAny ? 'changed' : 'nochange';
  }

  /**
   * Depth-first search from the current grid, propagating first from the
   * given dirty lines. Returns true when a grid satisfying every clue was
   * found (left in this.grid). At the root, full-grid probing runs: it is
   * the engine that cracks puzzles line solving cannot touch. Deeper in
   * the tree the cheaper one-line probe runs instead.
   */
  private search(dr: Uint8Array, dc: Uint8Array, depth: number): boolean {
    this.nodes++;
    if (this.work >= this.budget) return false;
    const st = this.propagate(dr, dc);
    if (st === 'solved') return true;
    if (st === 'contradiction') return false;
    // Probe until it stops moving anything.
    if (depth === 0) {
      for (;;) {
        const p = this.probeAll();
        if (p === 'solved') return true;
        if (p === 'contradiction') return false;
        if (p === 'nochange') break;
        const st2 = this.propagateAll();
        if (st2 === 'solved') return true;
        if (st2 === 'contradiction') return false;
        if (this.work >= this.budget) return false;
      }
    } else {
      for (;;) {
        const p = this.probeLine();
        if (p === 'solved') return true;
        if (p === 'contradiction') return false;
        if (p === 'nochange') break;
        const st2 = this.propagateAll();
        if (st2 === 'solved') return true;
        if (st2 === 'contradiction') return false;
        if (this.work >= this.budget) return false;
      }
    }
    if (this.work >= this.budget) return false;
    return this.branch(depth);
  }

  /** Branch on the most constrained line: its placements, or one cell. */
  private branch(depth: number): boolean {
    const { width: W, height: H } = this.puzzle;
    const line = this.mostConstrainedLine();
    const clue = line.isRow ? this.puzzle.rows[line.index] : this.puzzle.cols[line.index];
    const cur = this.readLine(line.isRow, line.index);
    const placements = this.placementsOf(cur, clue, 400);
    if (placements !== null && placements.length > 0) {
      // Order placements by agreement with the majority: for each cell count
      // in how many placements it is filled, then prefer the placements that
      // set the most cells to their majority value. The puzzle was drawn
      // from a random grid, so the consensus placement is usually right.
      const L = cur.length;
      const fillCount = new Int32Array(L);
      for (const pl of placements) {
        for (let i = 0; i < L; i++) if (pl[i] === FILLED) fillCount[i]++;
      }
      const n = placements.length;
      const scored = placements.map((pl) => {
        let score = 0;
        for (let i = 0; i < L; i++) {
          score += pl[i] === FILLED ? fillCount[i] : n - fillCount[i];
        }
        return { pl, score };
      });
      scored.sort((a, b) => b.score - a.score);
      for (const { pl } of scored) {
        if (this.work >= this.budget) return false;
        const child = new Solver(this.puzzle, this.budget - this.work);
        child.grid = this.grid.slice();
        child.writeLine(line.isRow, line.index, pl);
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (line.isRow) {
          dr[line.index] = 1;
          for (let x = 0; x < W; x++) dc[x] = 1;
        } else {
          dc[line.index] = 1;
          for (let y = 0; y < H; y++) dr[y] = 1;
        }
        child.nodes = this.nodes;
        if (child.search(dr, dc, depth + 1)) {
          this.grid = child.grid;
          this.work += child.work;
          this.nodes = child.nodes;
          return true;
        }
        this.work += child.work;
        this.nodes = child.nodes;
        if (this.work >= this.budget) return false;
      }
      return false;
    }
    // Too many placements (or none, which propagation would have caught as a
    // contradiction): branch on one cell of the line instead.
    let cell = -1;
    if (line.isRow) {
      for (let x = 0; x < W; x++) {
        if (this.grid[line.index * W + x] === UNKNOWN) {
          cell = line.index * W + x;
          break;
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (this.grid[y * W + line.index] === UNKNOWN) {
          cell = y * W + line.index;
          break;
        }
      }
    }
    if (cell < 0) return false;
    for (const v of [FILLED, EMPTY]) {
      if (this.work >= this.budget) return false;
      const child = new Solver(this.puzzle, this.budget - this.work);
      child.grid = this.grid.slice();
      child.grid[cell] = v;
      child.nodes = this.nodes;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(cell / W) | 0] = 1;
      dc[cell % W] = 1;
      if (child.search(dr, dc, depth + 1)) {
        this.grid = child.grid;
        this.work += child.work;
        this.nodes = child.nodes;
        return true;
      }
      this.work += child.work;
      this.nodes = child.nodes;
    }
    return false;
  }

  /** Solve the puzzle. Returns true when a grid satisfying every clue was found. */
  solve(): boolean {
    const { width: W, height: H } = this.puzzle;
    return this.search(new Uint8Array(H).fill(1), new Uint8Array(W).fill(1), 0);
  }
}

/** The block lengths of one line of cells (FILLED or not). */
function lineClue(cells: Int8Array | number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}


// ---------------------------------------------------------------------------
// Driver.
//
// Reads every instance under MAKEFUN_INPUT_DIR (default /input) and writes
// /output/<id>/solution.txt for each. The work budget is a fixed number of
// line solves per puzzle, scaled by the puzzle's area, so the output is a
// pure function of the input: no clock, no randomness, no environment input
// beyond the two directory variables the harness sets.
//
// A puzzle the budget runs out on is still answered with the best grid the
// search reached (unknown cells written as '.'), which is a validly formatted
// answer that simply earns no points.

/** Line solves allowed for one puzzle, by its area. Calibrated so the whole
 *  practice set finishes well inside the 60 second wall on one CPU. */
function budgetFor(width: number, height: number): number {
  const area = width * height;
  // Small puzzles need little; the 60-70 ones get the most. The scale keeps
  // the total work of a 10-puzzle set near one million line solves.
  if (area <= 700) return 60_000;
  if (area <= 1500) return 150_000;
  if (area <= 2600) return 300_000;
  return 350_000;
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const DEBUG = process.env.NONO_DEBUG === '1';
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = budgetFor(puzzle.width, puzzle.height);
  const solver = new Solver(puzzle, budget);
  const solved = solver.solve();
  if (DEBUG) {
    console.error(
      `${id} ${puzzle.width}x${puzzle.height} solved=${solved} work=${solver.work} nodes=${solver.nodes}`,
    );
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, solver.grid));
}
