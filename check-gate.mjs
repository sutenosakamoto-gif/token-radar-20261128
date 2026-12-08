// A local replica of the sealed gate's seven rows, for checking an output
// directory before anything is submitted. It mirrors reference/gate.json as
// the rules print it; the server's scorer is the authority, this only keeps
// surprises from reaching it.
//
//   node check-gate.mjs [output-dir] [snapshot.json]
// Defaults: output-dir = ./out, snapshot = the kit's sealed input.

import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { buildDossier } from './vendor/makefun-board.ts';

const outDir = process.argv[2] ?? 'out';
const snapPath = process.argv[3] ?? join(process.env.HOME ?? '', 'workspace/makefun-radar-kit/token-radar-01-kit/input/snapshot.json');

const results = [];
function row(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
}

const snapshot = JSON.parse(readFileSync(snapPath, 'utf8'));
const snapSlugs = new Set(snapshot.protocols.map((p) => p.slug));
const PLAIN = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

// ---- 1. dashboard_files
{
  const dir = join(outDir, 'dashboard');
  let ok = existsSync(dir);
  let detail = '';
  let files = [];
  if (ok) {
    files = readdirSync(dir, { recursive: true }).filter((n) => statSync(join(dir, n)).isFile());
    const total = files.reduce((s, n) => s + statSync(join(dir, n)).size, 0);
    const hasHtml = files.some((n) => n === 'index.html');
    const hasCss = files.some((n) => n.endsWith('.css'));
    const hasJs = files.some((n) => n.endsWith('.js'));
    if (!hasHtml || !hasCss || !hasJs) { ok = false; detail = 'needs index.html, a .css and a .js'; }
    if (files.length > 400 || total > 4_194_304) { ok = false; detail = `${files.length} files, ${total} bytes`; }
    for (const n of files) {
      if (!PLAIN.test(n.split('/').pop())) { ok = false; detail = `bad file name ${n}`; break; }
      const text = readFileSync(join(dir, n), 'utf8');
      if (/https?:\/\//.test(text)) { ok = false; detail = `network address in ${n}`; break; }
    }
    if (ok) detail = `${files.length} files, ${total} bytes, no network addresses`;
  } else detail = 'no dashboard/ directory';
  row('dashboard_files', ok, detail);
}

// ---- board (shared by rows 2-5)
const boardPath = join(outDir, 'board.json');
let board = null;
if (existsSync(boardPath)) {
  try { board = JSON.parse(readFileSync(boardPath, 'utf8')); } catch { board = null; }
}
const rows = board ? (Array.isArray(board) ? board : board.rows) : null;

// ---- 2. board_file
{
  let ok = Array.isArray(rows);
  let detail = '';
  if (ok) {
    const bytes = statSync(boardPath).size;
    if (rows.length < 100 || rows.length > 4000) { ok = false; detail = `${rows.length} rows`; }
    if (bytes > 8 * 1024 * 1024) { ok = false; detail = `${bytes} bytes`; }
    const seen = new Set();
    for (const r of rows) {
      if (!snapSlugs.has(r.slug)) { ok = false; detail = `invented slug ${r.slug}`; break; }
      if (seen.has(r.slug)) { ok = false; detail = `duplicate slug ${r.slug}`; break; }
      seen.add(r.slug);
      if (typeof r.name !== 'string' || r.name.length === 0) { ok = false; detail = `${r.slug} has no name`; break; }
      if (!Number.isSafeInteger(r.rank) || r.rank <= 0) { ok = false; detail = `${r.slug} has rank ${r.rank}`; break; }
      if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 1e14) { ok = false; detail = `${r.slug} has implied value ${r.implied_value_usd}`; break; }
      if (!Array.isArray(r.farm_steps)) { ok = false; detail = `${r.slug} has no farm_steps array`; break; }
    }
    if (ok) detail = `${rows.length} rows, ${bytes} bytes`;
  } else detail = 'board.json missing or unparsable';
  row('board_file', ok, detail);
}

// ---- 3. sorted_by_value
{
  let ok = Array.isArray(rows) && rows.length >= 2;
  let detail = '';
  if (ok) {
    const byRank = [...rows].sort((a, b) => a.rank - b.rank);
    for (let i = 0; i < byRank.length; i++) if (byRank[i].rank !== i + 1) { ok = false; detail = `rank ${i + 1} is ${byRank[i].rank}`; break; }
    if (ok) for (let i = 1; i < byRank.length; i++) {
      if (byRank[i].implied_value_usd > byRank[i - 1].implied_value_usd) { ok = false; detail = `rank ${i + 1} outranks rank ${i}`; break; }
    }
    if (ok && byRank[0].implied_value_usd === byRank[byRank.length - 1].implied_value_usd) { ok = false; detail = 'all rows share one implied value'; }
    if (ok) detail = 'ranks 1..N, values non-increasing';
  } else detail = 'no board to sort';
  row('sorted_by_value', ok, detail);
}

// ---- 4. coverage
{
  let ok = Array.isArray(rows);
  let detail = '';
  if (ok) {
    const slugs = new Set(rows.map((r) => r.slug));
    const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
    if (missing.length > 0) { ok = false; detail = `missing ${missing.join(', ')}`; }
    else detail = `all ${snapshot.watchlist.length} watchlist slugs present`;
  } else detail = 'no board to cover with';
  row('coverage', ok, detail);
}

// ---- 5. farm_steps
{
  let ok = Array.isArray(rows);
  let detail = '';
  if (ok) {
    outer: for (const r of rows) {
      if (r.farm_steps.length < 3 || r.farm_steps.length > 12) { ok = false; detail = `${r.slug} has ${r.farm_steps.length} steps`; break; }
      for (const s of r.farm_steps) {
        const t = typeof s === 'string' ? s.trim().length : 0;
        if (t < 20 || t > 600) { ok = false; detail = `${r.slug} has a step of ${t} characters`; break outer; }
      }
    }
    if (ok) detail = 'every row 3-12 steps of 20-600 characters';
  } else detail = 'no board to read steps from';
  row('farm_steps', ok, detail);
}

// ---- 6. screenshots
function imageSize(path) {
  const b = readFileSync(path);
  if (b.length >= 24 && b[0] === 0x89 && b[1] === 0x50) {
    return { type: 'png', w: b.readUInt32BE(16), h: b.readUInt32BE(20), bytes: b.length };
  }
  if (b.length >= 4 && b[0] === 0xff && b[1] === 0xd8) {
    let at = 2;
    while (at + 9 < b.length) {
      if (b[at] !== 0xff) break;
      const marker = b[at + 1];
      if (marker >= 0xc0 && marker <= 0xc3) return { type: 'jpeg', h: b.readUInt16BE(at + 5), w: b.readUInt16BE(at + 7), bytes: b.length };
      at += 2 + b.readUInt16BE(at + 2);
    }
  }
  return null;
}
{
  const dir = join(outDir, 'screenshots');
  let ok = existsSync(dir);
  let detail = '';
  if (ok) {
    const names = readdirSync(dir).filter((n) => !n.startsWith('.'));
    if (names.length < 3 || names.length > 4) { ok = false; detail = `${names.length} images`; }
    const parts = [];
    for (const n of names) {
      const info = imageSize(join(dir, n));
      if (!info) { ok = false; detail = `${n} is not a whole PNG or JPEG`; break; }
      const long = Math.max(info.w, info.h);
      const short = Math.min(info.w, info.h);
      if (info.bytes > 524_288) { ok = false; detail = `${n} is ${info.bytes} bytes`; break; }
      if (long > 1440 || short < 800) { ok = false; detail = `${n} is ${info.w}x${info.h}`; break; }
      parts.push(`${n} ${info.w}x${info.h} ${info.bytes}B`);
    }
    if (ok) detail = parts.join('; ');
  } else detail = 'no screenshots/ directory';
  row('screenshots', ok, detail);
}

// ---- 7. dossier_matches
{
  let ok = false;
  let detail = '';
  try {
    const rebuilt = Buffer.from(buildDossier(outDir, { text_max_bytes: 65_536 }));
    const written = readFileSync(join(outDir, 'dossier.json'));
    ok = rebuilt.equals(written) && written.length <= 1_572_864;
    detail = ok ? `dossier ${written.length} bytes, byte-identical to a rebuild` : `rebuilt ${rebuilt.length} bytes vs written ${written.length}`;
  } catch (err) {
    detail = `buildDossier refused: ${err.message}`;
  }
  row('dossier_matches', ok, detail);
}

const failed = results.filter((r) => !r.ok);
console.log(failed.length === 0 ? 'gate: 7/7 PASS' : `gate: ${failed.length} row(s) failed`);
process.exit(failed.length === 0 ? 0 : 1);
