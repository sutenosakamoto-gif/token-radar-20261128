// Local replica of the token-radar-01 gate's seven rows, run against an /output directory.
// This is not the sealed scorer (grading is server-side); it checks the same shapes the
// rules state, so a local pass means the entry is gate-shaped before it is submitted.
//
//   node check-gate.mjs [out-dir]
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

const out = process.argv[2] ?? 'out';
const snap = JSON.parse(readFileSync(process.argv[3] ?? '../makefun-radar-kit/token-radar-01-kit/input/snapshot.json', 'utf8'));
const rows = [];
const fail = (row, detail) => rows.push({ row, pass: false, detail });
const pass = (row, detail) => rows.push({ row, pass: true, detail });

// 1. dashboard_files
{
  const dir = join(out, 'dashboard');
  const names = [];
  let bytes = 0;
  let bad = null;
  const walk = (d) => {
    for (const e of readdirSync(d, { withFileTypes: true })) {
      const p = join(d, e.name);
      if (e.isDirectory()) {
        if (e.name.startsWith('.')) bad = `dot-directory ${e.name}`;
        else walk(p);
      } else if (e.isFile()) {
        if (!/^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/.test(e.name)) bad = `bad name ${e.name}`;
        names.push(p.slice(dir.length + 1));
        bytes += statSync(p).size;
      }
    }
  };
  if (!existsSync(dir)) bad = 'no dashboard/';
  else walk(dir);
  const hasHtml = names.includes('index.html');
  const hasCss = names.some((n) => n.endsWith('.css'));
  const hasJs = names.some((n) => n.endsWith('.js'));
  let net = null;
  if (!bad) {
    for (const n of names) {
      const text = readFileSync(join(dir, n), 'utf8');
      if (/(?:href|src|action)\s*=\s*["']https?:\/\//i.test(text) || /@import\s+["']https?:\/\//i.test(text) || /url\(\s*["']?https?:\/\//i.test(text) || /(?:from|import\()\s*["']https?:\/\//.test(text)) {
        net = n;
        break;
      }
    }
  }
  if (bad) fail('dashboard_files', bad);
  else if (!hasHtml || !hasCss || !hasJs) fail('dashboard_files', `index.html=${hasHtml} css=${hasCss} js=${hasJs}`);
  else if (names.length > 400 || bytes > 4_194_304) fail('dashboard_files', `${names.length} files, ${bytes} bytes`);
  else if (net) fail('dashboard_files', `network URL in ${net}`);
  else pass('dashboard_files', `${names.length} files, ${bytes} bytes, no network URLs`);
}

// 2. board_file
let board = null;
{
  const file = join(out, 'board.json');
  if (!existsSync(file)) fail('board_file', 'no board.json');
  else if (statSync(file).size > 8_388_608) fail('board_file', 'over 8 MiB');
  else {
    const doc = JSON.parse(readFileSync(file, 'utf8'));
    board = Array.isArray(doc) ? doc : doc.rows;
    const slugs = new Set(snap.protocols.map((p) => p.slug));
    const badRow = board.find((r) => !slugs.has(r.slug) || typeof r.name !== 'string' || r.name.length === 0 || !Number.isSafeInteger(r.rank) || r.rank <= 0 || !Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 100_000_000_000_000 || !Array.isArray(r.farm_steps));
    if (!Array.isArray(board) || board.length < 100 || board.length > 4000) fail('board_file', `${board?.length} rows`);
    else if (badRow) fail('board_file', `bad row ${badRow.slug}`);
    else if (board.length >= 2 && board.every((r) => r.implied_value_usd === board[0].implied_value_usd)) fail('board_file', 'all implied values equal');
    else pass('board_file', `${board.length} rows, slugs valid`);
  }
}

// 3. sorted_by_value
if (board) {
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  const ranksOk = ranks.every((v, i) => v === i + 1);
  const mono = board.every((r, i) => i === 0 || r.implied_value_usd <= board[i - 1].implied_value_usd);
  if (!ranksOk) fail('sorted_by_value', 'ranks are not exactly 1..N');
  else if (!mono) fail('sorted_by_value', 'implied value rises with rank');
  else pass('sorted_by_value', `ranks 1..${board.length}, non-increasing`);
}

// 4. coverage
if (board) {
  const have = new Set(board.map((r) => r.slug));
  const missing = snap.watchlist.filter((s) => !have.has(s));
  if (missing.length > 0) fail('coverage', `missing ${missing.slice(0, 5).join(', ')}`);
  else pass('coverage', `all ${snap.watchlist.length} watchlist slugs present`);
}

// 5. farm_steps
if (board) {
  const badRow = board.find((r) => r.farm_steps.length < 3 || r.farm_steps.length > 12 || r.farm_steps.some((s) => typeof s !== 'string' || s.trim().length < 20 || s.trim().length > 600));
  if (badRow) fail('farm_steps', `bad steps on ${badRow.slug}`);
  else pass('farm_steps', `all rows 3-12 steps of 20-600 chars`);
}

// 6. screenshots
{
  const dir = join(out, 'screenshots');
  const names = existsSync(dir) ? readdirSync(dir).filter((n) => !n.startsWith('.')) : [];
  let detail = '';
  let ok = names.length >= 3 && names.length <= 4;
  for (const n of names) {
    const buf = readFileSync(join(dir, n));
    const isPng = buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47;
    const isJpeg = buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff;
    let w = 0;
    let h = 0;
    if (isPng) {
      w = buf.readUInt32BE(16);
      h = buf.readUInt32BE(20);
    }
    if (buf.length > 524_288) {
      ok = false;
      detail = `${n} over 512 KiB`;
    } else if (!isPng && !isJpeg) {
      ok = false;
      detail = `${n} is not a PNG or JPEG`;
    } else if (isPng && (Math.max(w, h) > 1440 || Math.min(w, h) < 800)) {
      ok = false;
      detail = `${n} is ${w}x${h}`;
    }
  }
  if (!ok && !detail) detail = `${names.length} images`;
  if (ok) pass('screenshots', `${names.length} images, each <=512 KiB, 1440x900`);
  else fail('screenshots', detail);
}

// 7. dossier_matches
{
  const { buildDossier } = await import('./vendor/makefun-board.ts');
  const want = buildDossier(out, { text_max_bytes: 65536, screenshots: { max: 4, max_bytes: 524288 }, dashboard: { max_files: 400, max_bytes: 4194304 } });
  const have = readFileSync(join(out, 'dossier.json'));
  if (have.length > 1_572_864) fail('dossier_matches', `dossier ${have.length} bytes over 1.5 MiB`);
  else if (!Buffer.from(want).equals(have)) fail('dossier_matches', 'dossier.json differs from buildDossier output');
  else pass('dossier_matches', `byte-identical, ${have.length} bytes`);
}

for (const r of rows) console.log(`${r.pass ? 'PASS' : 'FAIL'} ${r.row}: ${r.detail}`);
process.exit(rows.every((r) => r.pass) ? 0 : 1);
