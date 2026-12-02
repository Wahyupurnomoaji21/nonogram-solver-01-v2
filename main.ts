// Nonogram solver v2 — DPLL-style constraint engine.
//
// Architecture (written from scratch, deliberately different from a
// belief-propagation / decimation solver):
//   1. Exact line scan: forward/backward dynamic programming over each
//      row/column clue, counting placements (capped) and deriving, for
//      every cell, whether it can be filled / empty plus capped placement
//      counts on both sides. One scan is exact for a single line.
//   2. Propagation: a worklist that re-scans a line whenever a crossing
//      cell changes, until no line forces anything new.
//   3. Consensus: when propagation stalls, take the line with the fewest
//      remaining placements, enumerate all of them, propagate each one,
//      and keep only what every surviving placement agrees on.
//   4. Probing: when consensus stalls, try both values of the undecided
//      cells of the most constrained line; a value whose propagation dies
//      forces the other value.
//   5. Search: chronological DPLL over single cells with restarts. The
//      restart budgets grow geometrically and are counted in search nodes,
//      never in wall-clock time, so two runs are byte-identical.
//   6. Budgets: every expensive step is charged to a deterministic work
//      counter (line scans). When the work runs out the puzzle is left
//      with a format-valid fallback grid, so the entry always answers
//      all ten instances.
//
// No clocks, no randomness, no network, no environment-driven variation.
// Only node:fs and node:path. Paths come from import.meta.url and the
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR variables.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const ON = 1;
const OFF = 2;

// Placement counts above this are all treated as "many": counting stays
// cheap and deterministic, and no branch decision needs an exact huge
// number.
const COUNT_CAP = 4096;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const raw = text.split('\n');
  const head = raw[0].trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(clue(raw[1 + r]));
  const cols: number[][] = [];
  for (let c = 0; c < w; c++) cols.push(clue(raw[1 + h + c]));
  return { w, h, rows, cols };
}

// Result of one exact scan of a single line against its clue.
interface LineScan {
  ok: boolean;
  total: number; // placements consistent with the current cells, capped
  canOn: Uint8Array; // cell may be ON in some consistent placement
  canOff: Uint8Array; // cell may be OFF in some consistent placement
  onWays: Float64Array; // capped placements with this cell ON
  offWays: Float64Array; // capped placements with this cell OFF
}

const capAdd = (a: number, b: number): number => {
  const s = a + b;
  return s > COUNT_CAP ? COUNT_CAP : s;
};
const capMul = (a: number, b: number): number => {
  const s = a * b;
  return s > COUNT_CAP ? COUNT_CAP : s;
};

// Exact forward/backward DP over one line. `cells` holds UNKNOWN/ON/OFF
// for the line's L cells. Scratch arrays are supplied by the caller so a
// scan allocates nothing.
function scanLine(
  clue: number[],
  cells: Int8Array,
  L: number,
  fOk: Uint8Array,
  fCnt: Float64Array,
  gOk: Uint8Array,
  gCnt: Float64Array,
  preOn: Int32Array,
  preOff: Int32Array,
  out: LineScan,
): void {
  const k = clue.length;
  const W = L + 1;
  preOn[0] = 0;
  preOff[0] = 0;
  for (let i = 0; i < L; i++) {
    preOn[i + 1] = preOn[i] + (cells[i] === ON ? 1 : 0);
    preOff[i + 1] = preOff[i] + (cells[i] === OFF ? 1 : 0);
  }
  // Forward: fOk[j][i] / fCnt[j][i] = first j blocks fit in first i cells.
  fOk[0] = 1;
  fCnt[0] = 1;
  for (let i = 1; i <= L; i++) {
    const clear = cells[i - 1] !== ON;
    fOk[i] = clear && fOk[i - 1] ? 1 : 0;
    fCnt[i] = clear ? fCnt[i - 1] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    fOk[base] = 0;
    fCnt[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      let cnt = 0;
      if (cells[i - 1] !== ON && fOk[base + i - 1]) {
        ok = 1;
        cnt = fCnt[base + i - 1];
      }
      if (i >= len && preOff[i] - preOff[i - len] === 0) {
        if (i - len === 0) {
          if (j === 1) {
            ok = 1;
            cnt = capAdd(cnt, 1);
          }
        } else if (cells[i - len - 1] !== ON && fOk[prev + i - len - 1]) {
          ok = 1;
          cnt = capAdd(cnt, fCnt[prev + i - len - 1]);
        }
      }
      fOk[base + i] = ok;
      fCnt[base + i] = cnt;
    }
  }
  // Backward: gOk[j][i] / gCnt[j][i] = blocks j..k-1 fit in cells [i, L).
  const last = k * W;
  gOk[last + L] = 1;
  gCnt[last + L] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const clear = cells[i] !== ON;
    gOk[last + i] = clear && gOk[last + i + 1] ? 1 : 0;
    gCnt[last + i] = clear ? gCnt[last + i + 1] : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    gOk[base + L] = 0;
    gCnt[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      let cnt = 0;
      if (cells[i] !== ON && gOk[base + i + 1]) {
        ok = 1;
        cnt = gCnt[base + i + 1];
      }
      if (i + len <= L && preOff[i + len] - preOff[i] === 0) {
        if (i + len === L) {
          if (j === k - 1) {
            ok = 1;
            cnt = capAdd(cnt, 1);
          }
        } else if (cells[i + len] !== ON && gOk[next + i + len + 1]) {
          ok = 1;
          cnt = capAdd(cnt, gCnt[next + i + len + 1]);
        }
      }
      gOk[base + i] = ok;
      gCnt[base + i] = cnt;
    }
  }
  const total = fCnt[k * W + L];
  out.ok = fOk[k * W + L] === 1;
  out.total = total;
  out.canOn.fill(0);
  out.canOff.fill(0);
  out.onWays.fill(0);
  out.offWays.fill(0);
  if (!out.ok) return;
  // A cell can be OFF when some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    if (cells[c] === ON) continue;
    let ways = 0;
    let any = false;
    for (let j = 0; j <= k; j++) {
      if (fOk[j * W + c] && gOk[j * W + c + 1]) {
        any = true;
        ways = capAdd(ways, capMul(fCnt[j * W + c], gCnt[j * W + c + 1]));
      }
    }
    if (any) {
      out.canOff[c] = 1;
      out.offWays[c] = ways;
    }
  }
  // A cell can be ON when some block covers it with a fitting prefix
  // (ending in an empty separator) and suffix.
  for (let c = 0; c < L; c++) {
    if (cells[c] === OFF) continue;
    let ways = 0;
    let any = false;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const aMin = c - len + 1 < 0 ? 0 : c - len + 1;
      const aMax = c < L - len ? c : L - len;
      for (let a = aMin; a <= aMax; a++) {
        if (preOff[a + len] - preOff[a] !== 0) continue;
        let pre = 0;
        let preOk = false;
        if (a === 0) {
          preOk = j === 0;
          pre = preOk ? 1 : 0;
        } else if (cells[a - 1] !== ON && fOk[j * W + a - 1]) {
          preOk = true;
          pre = fCnt[j * W + a - 1];
        }
        if (!preOk) continue;
        let suf = 0;
        let sufOk = false;
        if (a + len === L) {
          sufOk = j + 1 === k;
          suf = sufOk ? 1 : 0;
        } else if (cells[a + len] !== ON && gOk[(j + 1) * W + a + len + 1]) {
          sufOk = true;
          suf = gCnt[(j + 1) * W + a + len + 1];
        }
        if (!sufOk) continue;
        any = true;
        ways = capAdd(ways, capMul(pre, suf));
      }
    }
    if (any) {
      out.canOn[c] = 1;
      out.onWays[c] = ways;
    }
  }
}

// One puzzle's solving engine. A grid is an Int8Array of UNKNOWN/ON/OFF,
// row-major. The engine owns reusable scratch so the hot line scan never
// allocates.
type PropStatus = 'solved' | 'stuck' | 'dead' | 'budget';

class Engine {
  p: Puzzle;
  w: number;
  h: number;
  n: number;
  maxL: number;
  maxK: number;
  workUsed = 0;
  workLimit: number;
  // Reusable scratch, sized for the longest line / longest clue list.
  cells: Int8Array;
  fOk: Uint8Array;
  fCnt: Float64Array;
  gOk: Uint8Array;
  gCnt: Float64Array;
  preOn: Int32Array;
  preOff: Int32Array;
  scan: LineScan;
  queue: Int32Array;
  inQueue: Uint8Array;
  // Last exact scan result per line. At a propagation fixpoint every
  // line's entry is current: a line is re-scanned whenever one of its
  // cells changes, so branch choices can read these without re-scanning.
  lineTotal: Float64Array;
  lineOk: Uint8Array;
  // Positions forced by the last consensus / probing round, so the
  // next propagation can seed exactly the lines they touch.
  touchedPos: number[];
  // Reusable seed buffers for propagation (consumed synchronously).
  seedBuf: number[];
  cellSeedBuf: number[];
  seenLine: Int32Array;
  seenTick: number;

  constructor(p: Puzzle, workLimit: number) {
    this.p = p;
    this.w = p.w;
    this.h = p.h;
    this.n = p.w * p.h;
    this.maxL = Math.max(p.w, p.h);
    this.maxK = 1;
    for (const c of p.rows) if (c.length > this.maxK) this.maxK = c.length;
    for (const c of p.cols) if (c.length > this.maxK) this.maxK = c.length;
    this.workLimit = workLimit;
    const W = this.maxL + 1;
    const S = (this.maxK + 1) * W;
    this.cells = new Int8Array(this.maxL);
    this.fOk = new Uint8Array(S);
    this.fCnt = new Float64Array(S);
    this.gOk = new Uint8Array(S);
    this.gCnt = new Float64Array(S);
    this.preOn = new Int32Array(W);
    this.preOff = new Int32Array(W);
    this.scan = {
      ok: false,
      total: 0,
      canOn: new Uint8Array(this.maxL),
      canOff: new Uint8Array(this.maxL),
      onWays: new Float64Array(this.maxL),
      offWays: new Float64Array(this.maxL),
    };
    this.queue = new Int32Array(this.h + this.w + this.n);
    this.inQueue = new Uint8Array(this.h + this.w);
    this.lineTotal = new Float64Array(this.h + this.w);
    this.lineOk = new Uint8Array(this.h + this.w);
    this.touchedPos = [];
    this.seedBuf = [];
    this.cellSeedBuf = [];
    this.seenLine = new Int32Array(this.h + this.w);
    this.seenTick = 0;
  }

  // Seed lines for a branch that sets a whole line: the line itself
  // plus every crossing line (each gains one changed cell).
  branchSeeds(id: number): number[] {
    const buf = this.seedBuf;
    buf.length = 0;
    buf.push(id);
    if (id < this.h) {
      for (let c = 0; c < this.w; c++) buf.push(this.h + c);
    } else {
      for (let r = 0; r < this.h; r++) buf.push(r);
    }
    return buf;
  }

  // Seed lines for a branch that sets one cell: its row and column.
  cellSeeds(pos: number): number[] {
    const buf = this.cellSeedBuf;
    buf.length = 0;
    buf.push(Math.floor(pos / this.w));
    buf.push(this.h + (pos - Math.floor(pos / this.w) * this.w));
    return buf;
  }

  // Seed lines for a list of forced positions: their rows and columns,
  // deduplicated.
  positionSeeds(positions: number[]): number[] {
    const buf = this.seedBuf;
    buf.length = 0;
    this.seenTick++;
    for (const pos of positions) {
      const r = Math.floor(pos / this.w);
      const c = pos - r * this.w;
      if (this.seenLine[r] !== this.seenTick) {
        this.seenLine[r] = this.seenTick;
        buf.push(r);
      }
      const col = this.h + c;
      if (this.seenLine[col] !== this.seenTick) {
        this.seenLine[col] = this.seenTick;
        buf.push(col);
      }
    }
    return buf;
  }

  // Copy one line's cells into scratch. Line ids 0..h-1 are rows,
  // h..h+w-1 are columns.
  readLine(grid: Int8Array, id: number): number {
    if (id < this.h) {
      const r = id;
      for (let c = 0; c < this.w; c++) this.cells[c] = grid[r * this.w + c];
      return this.w;
    }
    const c = id - this.h;
    for (let r = 0; r < this.h; r++) this.cells[r] = grid[r * this.w + c];
    return this.h;
  }

  clueOf(id: number): number[] {
    return id < this.h ? this.p.rows[id] : this.p.cols[id - this.h];
  }

  // Scan one line of `grid`, charging one work unit. Returns false when
  // the work budget is spent (scan results are then meaningless).
  scanGridLine(grid: Int8Array, id: number): boolean {
    if (this.workUsed >= this.workLimit) return false;
    this.workUsed++;
    const L = this.readLine(grid, id);
    scanLine(this.clueOf(id), this.cells, L, this.fOk, this.fCnt, this.gOk, this.gCnt, this.preOn, this.preOff, this.scan);
    this.lineTotal[id] = this.scan.total;
    this.lineOk[id] = this.scan.ok ? 1 : 0;
    return true;
  }

  // Apply one line's forced cells to the grid. Returns the list of grid
  // positions that changed (into `changed`), or -1 on contradiction.
  applyForced(grid: Int8Array, id: number, changed: number[]): number {
    const L = id < this.h ? this.w : this.h;
    let count = 0;
    for (let i = 0; i < L; i++) {
      const pos = id < this.h ? id * this.w + i : i * this.w + (id - this.h);
      const cur = grid[pos];
      const on = this.scan.canOn[i] === 1;
      const off = this.scan.canOff[i] === 1;
      if (!on && !off) return -1;
      if (cur === UNKNOWN) {
        if (on && !off) {
          grid[pos] = ON;
          changed[count++] = pos;
        } else if (off && !on) {
          grid[pos] = OFF;
          changed[count++] = pos;
        }
      } else if ((cur === ON && !on) || (cur === OFF && !off)) {
        return -1;
      }
    }
    return count;
  }

  // Propagate exact line forcing to a fixpoint. `grid` is mutated.
  // `seed` lists the lines that may have become inconsistent since the
  // last fixpoint; when omitted, every line is seeded (the first call
  // on a fresh grid). A line is re-scanned only when one of its cells
  // changed, so a child search node pays only for the lines its branch
  // touched, plus the cascade they trigger.
  propagate(grid: Int8Array, seed?: number[]): PropStatus {
    const total = this.h + this.w;
    let head = 0;
    let tail = 0;
    // Clear stale queue flags: an earlier call that returned 'dead' or
    // 'budget' mid-way leaves lines marked queued although the queue
    // itself was reset; without this, those lines would never be
    // scanned again and propagation would miss contradictions.
    this.inQueue.fill(0);
    if (seed === undefined) {
      for (let i = 0; i < total; i++) {
        this.queue[tail++] = i;
        this.inQueue[i] = 1;
      }
    } else {
      for (const i of seed) {
        if (!this.inQueue[i]) {
          this.queue[tail++] = i;
          this.inQueue[i] = 1;
        }
      }
    }
    const changed: number[] = [];
    while (head < tail) {
      const id = this.queue[head++];
      this.inQueue[id] = 0;
      if (!this.scanGridLine(grid, id)) return 'budget';
      if (!this.scan.ok) return 'dead';
      const n = this.applyForced(grid, id, changed);
      if (n < 0) return 'dead';
      for (let t = 0; t < n; t++) {
        const pos = changed[t];
        const r = Math.floor(pos / this.w);
        const c = pos - r * this.w;
        const crossRow = this.h + c;
        if (id < this.h) {
          if (!this.inQueue[crossRow]) {
            this.queue[tail++] = crossRow;
            this.inQueue[crossRow] = 1;
          }
        } else {
          if (!this.inQueue[r]) {
            this.queue[tail++] = r;
            this.inQueue[r] = 1;
          }
        }
      }
    }
    for (let i = 0; i < this.n; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  // Count undecided cells of one line.
  lineUnknown(grid: Int8Array, id: number): number {
    let u = 0;
    if (id < this.h) {
      for (let c = 0; c < this.w; c++) if (grid[id * this.w + c] === UNKNOWN) u++;
    } else {
      const c = id - this.h;
      for (let r = 0; r < this.h; r++) if (grid[r * this.w + c] === UNKNOWN) u++;
    }
    return u;
  }

  // Enumerate every placement of one line consistent with `grid`, as
  // arrays of block start positions. Returns null when there are more
  // than `limit` placements. `grid` must already be propagated, so the
  // line's scan (already run) is feasible.
  enumeratePlacements(grid: Int8Array, id: number, limit: number): number[][] | null {
    const clue = this.clueOf(id);
    const L = id < this.h ? this.w : this.h;
    this.readLine(grid, id);
    const cells = this.cells;
    // Re-run the scan on this line so fOk/gOk describe it.
    scanLine(clue, cells, L, this.fOk, this.fCnt, this.gOk, this.gCnt, this.preOn, this.preOff, this.scan);
    if (!this.scan.ok) return [];
    const W = L + 1;
    const k = clue.length;
    const starts: number[] = new Array(k).fill(0);
    const found: number[][] = [];
    const preOn = this.preOn;
    const preOff = this.preOff;
    const fOk = this.fOk;
    const gOk = this.gOk;
    const rec = (j: number, pos: number): boolean => {
      if (found.length > limit) return false;
      if (j === k) {
        // Cells from pos onward must all be OFF; pos can be L + 1 when
        // the last block ends exactly at L, in which case the range is
        // empty and the placement stands.
        if (pos > L || preOn[L] - preOn[pos] === 0) {
          found.push(starts.slice());
        }
        return true;
      }
      const len = clue[j];
      for (let a = pos; a + len <= L; a++) {
        if (a > 0 && cells[a - 1] === ON) continue;
        if (preOn[a] - preOn[pos] !== 0) continue;
        if (preOff[a + len] - preOff[a] !== 0) continue;
        // Prefix before the separator must hold the earlier blocks.
        if (a > 0 && !fOk[j * W + a - 1]) continue;
        if (a === 0 && j !== 0) continue;
        // Suffix after this block must hold the later blocks.
        if (a + len === L) {
          if (j + 1 !== k) continue;
        } else {
          if (cells[a + len] === ON) continue;
          if (!gOk[(j + 1) * W + a + len + 1]) continue;
        }
        starts[j] = a;
        if (!rec(j + 1, a + len + 1)) return false;
        if (found.length > limit) return false;
      }
      return true;
    };
    rec(0, 0);
    if (found.length > limit) return null;
    return found;
  }

  // Write one placement into a grid copy: cells of the line become ON
  // inside blocks, OFF elsewhere.
  applyPlacement(grid: Int8Array, id: number, starts: number[]): void {
    const clue = this.clueOf(id);
    const L = id < this.h ? this.w : this.h;
    const put = (i: number, v: number): void => {
      const pos = id < this.h ? id * this.w + i : i * this.w + (id - this.h);
      grid[pos] = v;
    };
    for (let i = 0; i < L; i++) put(i, OFF);
    for (let j = 0; j < clue.length; j++) {
      for (let t = 0; t < clue[j]; t++) put(starts[j] + t, ON);
    }
  }

  // Does this grid satisfy every clue exactly?
  verify(grid: Int8Array): boolean {
    for (let r = 0; r < this.h; r++) {
      if (!this.lineMatches(grid, r, this.p.rows[r], true)) return false;
    }
    for (let c = 0; c < this.w; c++) {
      if (!this.lineMatches(grid, c, this.p.cols[c], false)) return false;
    }
    return true;
  }

  lineMatches(grid: Int8Array, idx: number, clue: number[], isRow: boolean): boolean {
    const L = isRow ? this.w : this.h;
    let j = 0;
    let run = 0;
    for (let i = 0; i < L; i++) {
      const pos = isRow ? idx * this.w + i : i * this.w + idx;
      if (grid[pos] === ON) {
        run++;
      } else {
        if (run > 0) {
          if (j >= clue.length || clue[j] !== run) return false;
          j++;
          run = 0;
        }
      }
    }
    if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
    }
    return j === clue.length;
  }
}

// Consensus, probing and DPLL search built on one Engine.

// Find the undecided line with the fewest consistent placements,
// reading the totals recorded by the last propagation fixpoint (no
// re-scan). Returns its id, or -1 when every line is decided.
function mostConstrainedLine(e: Engine, grid: Int8Array): number {
  let best = -1;
  let bestTotal = Infinity;
  let bestUnknown = -1;
  const total = e.h + e.w;
  for (let id = 0; id < total; id++) {
    const u = e.lineUnknown(grid, id);
    if (u === 0) continue;
    const t = e.lineTotal[id];
    if (t < bestTotal || (t === bestTotal && u > bestUnknown)) {
      best = id;
      bestTotal = t;
      bestUnknown = u;
    }
  }
  return best;
}

// Consensus round: enumerate the placements of the most constrained
// line, propagate each, keep what all survivors agree on. Returns the
// number of cells forced by consensus, -1 on contradiction, 0 when
// consensus found nothing new (or was not applicable).
function consensusRound(e: Engine, grid: Int8Array): number {
  const id = mostConstrainedLine(e, grid);
  if (id < 0) return 0;
  if (e.lineTotal[id] > 48 || e.lineTotal[id] < 2) return 0;
  const placements = e.enumeratePlacements(grid, id, 48);
  if (placements === null || placements.length === 0) return placements === null ? 0 : -1;
  const survivors: Int8Array[] = [];
  for (const starts of placements) {
    const trial = grid.slice();
    e.applyPlacement(trial, id, starts);
    const st = e.propagate(trial, e.branchSeeds(id));
    if (st === 'dead') continue;
    if (st === 'budget') return 0;
    survivors.push(trial);
  }
  if (survivors.length === 0) return -1;
  e.touchedPos.length = 0;
  if (survivors.length === 1) {
    let forced = 0;
    for (let i = 0; i < e.n; i++) {
      if (grid[i] === UNKNOWN && survivors[0][i] !== UNKNOWN) {
        grid[i] = survivors[0][i];
        e.touchedPos.push(i);
        forced++;
      }
    }
    return forced;
  }
  let forced = 0;
  for (let i = 0; i < e.n; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const v = survivors[0][i];
    if (v === UNKNOWN) continue;
    let agree = true;
    for (let s = 1; s < survivors.length; s++) {
      if (survivors[s][i] !== v) {
        agree = false;
        break;
      }
    }
    if (agree) {
      grid[i] = v;
      e.touchedPos.push(i);
      forced++;
    }
  }
  return forced;
}

// Full probing with intersection ("settle"): try both values of every
// undecided cell with propagation. A value that contradicts forces the
// other; when both values survive, every cell the two trials agree on
// is forced too (it holds whatever the cell turns out to be). Sweeps
// repeat while they teach anything. `workCap` is an absolute cap on
// the engine's work counter for this call; hitting it returns
// 'budget' and leaves the grid improved but unsettled.
function probeSettle(e: Engine, grid: Int8Array, workCap: number, maxSweeps: number): PropStatus {
  const first = e.propagate(grid);
  if (first !== 'stuck') return first;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let moved = false;
    for (let pos = 0; pos < e.n; pos++) {
      if (grid[pos] !== UNKNOWN) continue;
      if (e.workUsed >= workCap) return 'budget';
      const seeds = e.cellSeeds(pos);
      const trialOn = grid.slice();
      trialOn[pos] = ON;
      const onStatus = e.propagate(trialOn, seeds);
      if (onStatus === 'budget') return 'budget';
      if (onStatus === 'solved' && e.verify(trialOn)) {
        grid.set(trialOn);
        return 'solved';
      }
      const trialOff = grid.slice();
      trialOff[pos] = OFF;
      const offStatus = e.propagate(trialOff, seeds);
      if (offStatus === 'budget') return 'budget';
      if (offStatus === 'solved' && e.verify(trialOff)) {
        grid.set(trialOff);
        return 'solved';
      }
      if (onStatus === 'dead' && offStatus === 'dead') return 'dead';
      if (onStatus === 'dead') {
        grid.set(trialOff);
        moved = true;
        continue;
      }
      if (offStatus === 'dead') {
        grid.set(trialOn);
        moved = true;
        continue;
      }
      // Both survive: keep what they agree on.
      let agreed = false;
      for (let i = 0; i < e.n; i++) {
        if (grid[i] === UNKNOWN && trialOn[i] !== UNKNOWN && trialOn[i] === trialOff[i]) {
          grid[i] = trialOn[i];
          e.touchedPos.push(i);
          agreed = true;
        }
      }
      if (agreed) {
        moved = true;
        const st = e.propagate(grid, e.positionSeeds(e.touchedPos));
        e.touchedPos.length = 0;
        if (st === 'solved') return e.verify(grid) ? 'solved' : 'stuck';
        if (st === 'dead') return 'dead';
        if (st === 'budget') return 'budget';
      }
    }
    if (!moved) break;
    const st = e.propagate(grid);
    if (st !== 'stuck') return st;
  }
  return 'stuck';
}

// DPLL search state, shared across one restart ladder.
interface SearchState {
  nodes: number; // branches tried in this restart
  nodeLimit: number;
  aborted: boolean;
}

// The branch cell: the first undecided cell of the line (row, then
// column) with the fewest undecided cells. Deterministic.
function branchCell(e: Engine, grid: Int8Array): number {
  let best = -1;
  let bestCount = Infinity;
  const total = e.h + e.w;
  for (let id = 0; id < total; id++) {
    const L = id < e.h ? e.w : e.h;
    let n = 0;
    let first = -1;
    for (let i = 0; i < L; i++) {
      const pos = id < e.h ? id * e.w + i : i * e.w + (id - e.h);
      if (grid[pos] === UNKNOWN) {
        n++;
        if (first < 0) first = pos;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search with probing settle at every node: settle the
// grid (propagation + full probing), branch on one cell, recurse.
// `rank` flips the value order across restarts. Returns true when a
// verified solution was written into `grid`.
function dpll(e: Engine, grid: Int8Array, st: SearchState, rank: number): boolean {
  // Settle this node. Probing settle is powerful but pricey: use it
  // only on small/medium grids, where probing actually teaches
  // anything; on big grids probing burns the budget for ~nothing, so
  // plain propagation leaves more work for the search itself.
  let settled: PropStatus;
  if (e.n > 2600) {
    settled = e.propagate(grid);
  } else {
    settled = probeSettle(e, grid, e.workLimit, 1);
    if (settled === 'budget') {
      const prop = e.propagate(grid);
      if (prop === 'solved') return e.verify(grid);
      if (prop !== 'stuck') return false;
      settled = 'stuck';
    }
  }
  if (settled === 'solved') return e.verify(grid);
  if (settled !== 'stuck') return false;
  if (st.nodes >= st.nodeLimit) {
    st.aborted = true;
    return false;
  }
  const cell = branchCell(e, grid);
  if (cell < 0) return false;
  st.nodes++;
  const order = rank % 2 === 0 ? [ON, OFF] : [OFF, ON];
  for (const v of order) {
    const trial = grid.slice();
    trial[cell] = v;
    if (dpll(e, trial, st, rank)) {
      grid.set(trial);
      return true;
    }
    if (st.aborted) return false;
  }
  return false;
}

// Solve one puzzle. Returns a full grid (verified when possible) plus
// the work spent, so the driver can budget the remaining set. When the
// work runs out, undecided cells are left UNKNOWN and the caller renders
// them as '.'.
function solvePuzzle(p: Puzzle, workLimit: number): { grid: Int8Array; workUsed: number } {
  const e = new Engine(p, workLimit);
  const grid = new Int8Array(e.n);
  const done = (g: Int8Array): { grid: Int8Array; workUsed: number } => ({ grid: g, workUsed: e.workUsed });
  const prop = e.propagate(grid);
  if (prop === 'solved' && e.verify(grid)) return done(grid);
  if (prop === 'dead' || prop === 'budget') return done(grid);
  // Consensus rounds: each round either forces cells or stalls.
  for (let round = 0; round < 8; round++) {
    const st = e.propagate(grid, round === 0 ? undefined : e.positionSeeds(e.touchedPos));
    if (st === 'solved') return done(grid);
    if (st !== 'stuck') break;
    const forced = consensusRound(e, grid);
    if (forced < 0) break;
    if (forced === 0) break;
  }
  // Probing settle at the root: full probing with intersection, a few
  // sweeps while it keeps teaching. On big grids one sweep is enough
  // to learn that probing teaches almost nothing there; further sweeps
  // would only burn the budget. The probe work cap is the whole
  // puzzle budget: probing stops by work, never by the clock.
  const settled = probeSettle(e, grid, e.workLimit, e.n > 2600 ? 1 : 4);
  if (settled === 'solved') return done(grid);
  if (settled === 'dead') return done(grid);
  // DPLL restarts with geometrically growing node budgets. Each node
  // settles by probing, then branches on one cell; the value order
  // flips across restarts.
  const ladders = [16, 64, 256, 1024, 4096];
  for (let r = 0; r < ladders.length; r++) {
    const st: SearchState = { nodes: 0, nodeLimit: ladders[r], aborted: false };
    const trial = grid.slice();
    if (dpll(e, trial, st, r)) {
      if (e.verify(trial)) return done(trial);
      return done(grid);
    }
    if (!st.aborted) break; // search exhausted: no solution in this space
    if (e.workUsed >= e.workLimit) break;
  }
  return done(grid);
}

// Driver: read every instance, solve it within its work budget, write
// every answer. Work is budgeted per puzzle by size, with a global cap
// across the set, so the whole run stays inside the wall on any set.
function render(grid: Int8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let r = 0; r < h; r++) {
    let s = '';
    for (let c = 0; c < w; c++) {
      s += grid[r * w + c] === ON ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  // Global work cap across the set (line scans). Measured throughput is
  // roughly 30k scans/s, so 600k scans is ~20 s of work: inside the
  // 60 s wall with margin for a harder final set and a slower grader
  // machine. Per-puzzle caps are tiered by size: small puzzles need
  // little, medium ones need room for full probing (a 44x43 puzzle
  // takes ~77k), big ones get a bounded chance (probing teaches almost
  // nothing there, so a bigger cap would only burn the wall). Each
  // puzzle is charged only the work it actually spent.
  let globalLeft = 600000;
  for (let k = 0; k < ids.length; k++) {
    const id = ids[k];
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const cells = p.w * p.h;
    const sizeCap = cells <= 1000 ? 20000 : cells <= 2600 ? 130000 : 50000;
    const remaining = ids.length - k;
    const share = Math.floor(globalLeft / remaining);
    const cap = Math.min(sizeCap, Math.max(8000, share * 2));
    const { grid, workUsed } = solvePuzzle(p, cap);
    globalLeft -= workUsed;
    if (globalLeft < 0) globalLeft = 0;
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), render(grid, p.w, p.h));
  }
}

main();
