// Nonogram solver — v6: BP-guided DFS, portfolio of BP configs.
// Exact DP line solver + dirty-line propagation (v5, validated) +
// belief propagation (exact weighted forward-backward per line, cavity messages)
// to order cells and guess values; DFS branches in confidence order.
// Deterministic work budgets (nodes / line solves); no clock reads.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

function parse(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

// Scratch buffers (max line length 128, max blocks 64). solveLine is never re-entrant.
const S_noE = new Int32Array(129), S_noF = new Int32Array(129);
const S_fwd = new Uint8Array(65 * 129), S_bwd = new Uint8Array(65 * 130);
const S_canE = new Uint8Array(128), S_mark = new Int32Array(129);
const S_rD = new Uint8Array(128), S_cD = new Uint8Array(128);
const S_rb = new Int8Array(128), S_ro = new Int8Array(128);
const S_cb = new Int8Array(128), S_co = new Int8Array(128);

// Solve one line exactly: writes cells every consistent placement agrees on into out.
// Returns false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const noE = S_noE, noF = S_noF, fwd = S_fwd, bwd = S_bwd, canE = S_canE, mark = S_mark;
  noE[0] = 0; noF[0] = 0;
  for (let i = 0; i < L; i++) {
    noE[i + 1] = noE[i] + (line[i] === 2 ? 1 : 0);
    noF[i + 1] = noF[i] + (line[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a, b) => noE[b] - noE[a] === 0;
  const noFilled = (a, b) => noF[b] - noF[a] === 0;
  const W1 = 129, W2 = 130;
  // Boundary cells the DP never writes (reused buffers may hold stale values):
  // fwd[j][0] = 0 for j>=1 (blocks cannot fit in an empty prefix);
  // bwd[j][L] = 0 for j<k (blocks remain, empty suffix).
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== 1 && fwd[(j - 1) * W1 + s - 1] === 1);
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== 1 && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1);
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === 1) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) mark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? 0 : f ? 1 : 2;
  }
  return true;
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, g) {
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.H; y++) {
    if (!same(lineClue(g.subarray(y * p.W, (y + 1) * p.W)), p.rows[y])) return false;
  }
  for (let x = 0; x < p.W; x++) {
    const col = [];
    for (let y = 0; y < p.H; y++) col.push(g[y * p.W + x]);
    if (!same(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

let workLeft = 0; // deterministic work budget (line solves), per puzzle
let exhausted = false;

// Propagation to fixpoint over dirty lines. seedCell >= 0: only that cell's row/col start dirty.
// Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(p, g, seedCell = -1) {
  const { W, H, rows, cols } = p;
  const rD = S_rD, cD = S_cD, rb = S_rb, ro = S_ro, cb = S_cb, co = S_co;
  rD.fill(0, 0, H); cD.fill(0, 0, W);
  if (seedCell < 0) { rD.fill(1, 0, H); cD.fill(1, 0, W); }
  else { rD[(seedCell / W) | 0] = 1; cD[seedCell % W] = 1; }
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rb[x] = g[y * W + x]; if (rb[x] === 0) unk++; }
      if (unk === 0) continue;
      if (--workLeft < 0) { exhausted = true; return 'stuck'; }
      if (!solveLine(rb.subarray(0, W), rows[y], ro)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (ro[x] !== rb[x]) { g[y * W + x] = ro[x]; cD[x] = 1; changed = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cb[y] = g[y * W + x]; if (cb[y] === 0) unk++; }
      if (unk === 0) continue;
      if (--workLeft < 0) { exhausted = true; return 'stuck'; }
      if (!solveLine(cb.subarray(0, H), cols[x], co)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (co[y] !== cb[y]) { g[y * W + x] = co[y]; rD[y] = 1; changed = true; }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < g.length; i++) if (g[i] === 0) return 'stuck';
  return verify(p, g) ? 'solved' : 'contradiction';
}

// ---------- belief propagation (weighted forward-backward, log domain) ----------
const NEG = -Infinity;
function logaddexp(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = a > b ? a : b;
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

// Weighted line marginals: q[i] = external P(cell i filled); known: 0 unknown, 1 filled, 2 empty.
// Fills out[i] = P(cell i filled | clue, q). Returns false if infeasible.
function lineMarginals(q, known, clue, out) {
  const L = q.length, k = clue.length;
  const lw0 = new Float64Array(L), lw1 = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    if (known[i] === 1) { lw0[i] = NEG; lw1[i] = 0; }
    else if (known[i] === 2) { lw0[i] = 0; lw1[i] = NEG; }
    else {
      const qq = q[i] < 1e-9 ? 1e-9 : q[i] > 1 - 1e-9 ? 1 - 1e-9 : q[i];
      lw0[i] = Math.log(1 - qq); lw1[i] = Math.log(qq);
    }
  }
  const pw = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) pw[i + 1] = pw[i] + lw1[i];
  const sw0 = new Float64Array(L + 1);
  for (let i = L - 1; i >= 0; i--) sw0[i] = sw0[i + 1] + lw0[i];
  const W1 = L + 1;
  const F = new Float64Array((k + 1) * W1).fill(NEG);
  for (let i = 0; i <= L; i++) F[i] = sw0[0] - sw0[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = F[j * W1 + i - 1] === NEG ? NEG : F[j * W1 + i - 1] + lw0[i - 1];
      const s = i - len;
      if (s >= 0) {
        let prev;
        if (j === 1) prev = F[s];
        else prev = s >= 1 ? (F[(j - 1) * W1 + s - 1] === NEG ? NEG : F[(j - 1) * W1 + s - 1] + lw0[s - 1]) : NEG;
        if (prev !== NEG) v = logaddexp(v, prev + (pw[i] - pw[s]));
      }
      F[j * W1 + i] = v;
    }
  }
  const Z = F[k * W1 + L];
  if (Z === NEG) return false;
  const W2 = L + 2;
  const B = new Float64Array((k + 1) * W2).fill(NEG);
  for (let i = 0; i <= L; i++) B[k * W2 + i] = sw0[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = B[j * W2 + i + 1] === NEG ? NEG : B[j * W2 + i + 1] + lw0[i];
      const e = i + len;
      if (e <= L) {
        let nxt;
        if (j === k - 1) nxt = B[k * W2 + e];
        else nxt = e < L ? (B[(j + 1) * W2 + e + 1] === NEG ? NEG : B[(j + 1) * W2 + e + 1] + lw0[e]) : NEG;
        if (nxt !== NEG) v = logaddexp(v, nxt + (pw[e] - pw[i]));
      }
      B[j * W2 + i] = v;
    }
  }
  const diff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      let pre, suf;
      if (j === 0) pre = F[s];
      else {
        if (s < 1) continue;
        pre = F[j * W1 + s - 1] === NEG ? NEG : F[j * W1 + s - 1] + lw0[s - 1];
      }
      if (pre === NEG) continue;
      if (j === k - 1) suf = B[k * W2 + e];
      else {
        if (e >= L) continue;
        suf = B[(j + 1) * W2 + e + 1] === NEG ? NEG : B[(j + 1) * W2 + e + 1] + lw0[e];
      }
      if (suf === NEG) continue;
      const w = Math.exp(pre + (pw[e] - pw[s]) + suf - Z);
      if (w > 0) { diff[s] += w; diff[e] -= w; }
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    out[c] = run > 1 ? 1 : run < 0 ? 0 : run;
  }
  return true;
}

function bpSweep(p, g, rowMsg, colMsg, alpha) {
  const { W, H, rows, cols } = p;
  let maxChange = 0;
  const q = new Float64Array(Math.max(W, H));
  const known = new Int8Array(Math.max(W, H));
  const marg = new Float64Array(Math.max(W, H));
  const setMsg = (msg, idx, v) => {
    const old = msg[idx];
    const nv = old + alpha * (v - old);
    msg[idx] = nv;
    const d = Math.abs(nv - old);
    if (d > maxChange) maxChange = d;
  };
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) { const gv = g[y * W + x]; known[x] = gv; q[x] = colMsg[y * W + x]; if (!gv) unk++; }
    if (!unk) continue;
    if (!lineMarginals(q.subarray(0, W), known.subarray(0, W), rows[y], marg.subarray(0, W))) return { ok: false, maxChange };
    for (let x = 0; x < W; x++) {
      if (known[x]) continue;
      const qq = q[x] < 1e-6 ? 1e-6 : q[x] > 1 - 1e-6 ? 1 - 1e-6 : q[x];
      const m = marg[x];
      const a = m / qq, b = (1 - m) / (1 - qq);
      setMsg(rowMsg, y * W + x, a / (a + b));
    }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) { const gv = g[y * W + x]; known[y] = gv; q[y] = rowMsg[y * W + x]; if (!gv) unk++; }
    if (!unk) continue;
    if (!lineMarginals(q.subarray(0, H), known.subarray(0, H), cols[x], marg.subarray(0, H))) return { ok: false, maxChange };
    for (let y = 0; y < H; y++) {
      if (known[y]) continue;
      const qq = q[y] < 1e-6 ? 1e-6 : q[y] > 1 - 1e-6 ? 1 - 1e-6 : q[y];
      const m = marg[y];
      const a = m / qq, b = (1 - m) / (1 - qq);
      setMsg(colMsg, y * W + x, a / (a + b));
    }
  }
  return { ok: true, maxChange };
}

function belief(rowMsg, colMsg, i) {
  const r = rowMsg[i], c = colMsg[i];
  const a = r * c, b = (1 - r) * (1 - c);
  return a / (a + b);
}

// ---------- portfolio DFS for one puzzle ----------
const CONFIGS = [
  { alpha: 0.7, sweeps: 60 },
  { alpha: 0.5, sweeps: 25 },
  { alpha: 0.3, sweeps: 60 },
  { alpha: 0.5, sweeps: 60 },
  { alpha: 0.9, sweeps: 60 },
];
let totalNodes = 0;
const NODE_BUDGET = 1200;
const GLOBAL_NODE_BUDGET = 30000;

function solvePuzzle(p) {
  const N = p.W * p.H;
  for (const cfg of CONFIGS) {
    if (totalNodes > GLOBAL_NODE_BUDGET) break;
    const g = new Uint8Array(N);
    const rowMsg = new Float64Array(N).fill(0.5);
    const colMsg = new Float64Array(N).fill(0.5);
    let bpOk = true;
    for (let s = 0; s < cfg.sweeps; s++) {
      const r = bpSweep(p, g, rowMsg, colMsg, cfg.alpha);
      if (!r.ok) { bpOk = false; break; }
      if (r.maxChange < 0.01) break;
    }
    if (!bpOk) continue;
    const order = [];
    for (let i = 0; i < N; i++) order.push(i);
    order.sort((a, b) => Math.abs(belief(rowMsg, colMsg, b) - 0.5) - Math.abs(belief(rowMsg, colMsg, a) - 0.5));
    const hint = new Uint8Array(N);
    for (let i = 0; i < N; i++) hint[i] = belief(rowMsg, colMsg, i) > 0.5 ? 1 : 2;
    workLeft = 5000000; exhausted = false;
    const r0 = propagate(p, g);
    if (r0 === 'solved') return g;
    if (r0 === 'contradiction') continue;
    let nodes = 0;
    const dfs = (g) => {
      nodes++;
      totalNodes++;
      if (nodes > NODE_BUDGET || totalNodes > GLOBAL_NODE_BUDGET) return false;
      let cell = -1;
      for (const i of order) { if (g[i] === 0) { cell = i; break; } }
      if (cell < 0) return verify(p, g);
      const hv = hint[cell];
      const vals = hv === 1 ? [1, 2] : [2, 1];
      for (const v of vals) {
        const g2 = g.slice();
        g2[cell] = v;
        const r = propagate(p, g2, cell);
        if (r === 'solved') { g.set(g2); return true; }
        if (r === 'contradiction' || exhausted) continue;
        if (dfs(g2)) { g.set(g2); return true; }
        if (exhausted || nodes > NODE_BUDGET || totalNodes > GLOBAL_NODE_BUDGET) return false;
      }
      return false;
    };
    if (dfs(g)) return g;
  }
  return null;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  let g = solvePuzzle(p);
  if (!g) g = new Uint8Array(p.W * p.H).fill(2); // all-empty: valid format, 0 pts, keeps instance answered
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += g[y * p.W + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
