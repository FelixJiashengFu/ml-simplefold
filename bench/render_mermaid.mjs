// Render every ```mermaid block of the given Markdown files with Mermaid in a real
// browser (the Google Chrome that is already installed, driven by playwright-core), so
// the size and the legibility of a diagram are measured, not guessed. check_mermaid.mjs
// only parses: jsdom has no layout, so it can say a diagram is valid but not that it fits.
//
// Per diagram it prints
//   - the natural SVG size in px, and whether Mermaid reported an error (a rendered
//     "Syntax error" bomb counts as one);
//   - whether a label sticks out of its node or edge-label box, a label lies over a
//     node, or anything is cut off by the SVG;
//   - the WCAG contrast of every label against what it sits on and of the lines against
//     the page (floors 4.5:1 and 3:1), which is what --theme dark is there to check;
//   - what a text column of --column px (GitHub's is about 830) does to it. Mermaid's
//     SVG is width 100% with max-width = its natural width, so it keeps its size when it
//     fits and shrinks proportionally when it does not; the text that is left must stay
//     at --min-font px or more;
//   - a hint when Mermaid itself wraps a label inside a run of Chinese text (it wraps at
//     a fixed width and Chinese has no spaces, so it cuts words in two; a <br/> you wrote
//     is not reported).
// With --png <dir> it saves two screenshots per diagram: at natural size, and as it
// sits in the column (the names get -dark, -neutral... for a theme other than default).
//
// Setup, once. This adds nothing to package.json or the lockfile (the cache dir is
// git-ignored); `npm install` / `npm ci` prune the package again, so repeat it after them:
//
//   npm_config_cache="$PWD/.npmcache" npm install --no-save playwright-core
//
// No browser is downloaded (playwright-core ships none). It launches the installed Chrome
// (channel "chrome", or the executable in $CHROME_PATH) with a throw-away profile, never
// your own, and if Chrome cannot be launched it says so and stops. Mermaid comes from
// node_modules/mermaid/dist, the classic-script bundle (the .mjs builds are ES modules,
// which do not load over file://).
//
//   node bench/render_mermaid.mjs README.md docs/ARCHITECTURE.md
//   node bench/render_mermaid.mjs --png /tmp/mermaid README.md docs/ARCHITECTURE.md
//   node bench/render_mermaid.mjs --theme dark README.md docs/ARCHITECTURE.md
//
// GitHub draws a diagram in the reader's colour scheme, with its own copy of Mermaid
// (not necessarily the version in node_modules). --theme dark draws with Mermaid's dark
// theme on GitHub's dark page colour (#0d1117). --config '<json>' is merged into the
// options of mermaid.initialize, to see what another setup does, for instance what the
// 16 px text that older Mermaid versions drew does to the width:
//
//   --config '{"themeVariables":{"fontSize":"16px"}}'
//
// Options: --png <dir>   --theme <default|dark|neutral|forest|base>   --column <px, 830>
//          --min-font <px, 11>   --dpr <n, 2>   --config <json>
// Exit status: 0 every diagram is fine, 1 a diagram failed, 2 the script could not run.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

function die(msg) {
  console.error(msg);
  process.exit(2);
}

const THEMES = ['default', 'dark', 'neutral', 'forest', 'base'];
const opt = { png: null, column: 830, minFont: 11, dpr: 2, theme: null, config: {} };
const files = [];
const argv = process.argv.slice(2);
const next = (i) => (i + 1 < argv.length ? argv[i + 1] : die(`${argv[i]} needs a value`));
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (a === '--png') opt.png = next(i++);
  else if (a === '--theme') opt.theme = next(i++);
  else if (a === '--column') opt.column = Number(next(i++));
  else if (a === '--min-font') opt.minFont = Number(next(i++));
  else if (a === '--dpr') opt.dpr = Number(next(i++));
  else if (a === '--config') {
    try { opt.config = JSON.parse(next(i++)); } catch (e) { die(`--config is not valid JSON: ${e.message}`); }
  } else if (a.startsWith('-')) die(`unknown option ${a}`);
  else files.push(a);
}
if (!files.length) die('usage: node bench/render_mermaid.mjs [--png <dir>] [--theme <name>] [--column <px>] [--min-font <px>] [--dpr <n>] [--config <json>] <file.md>...');
if (![opt.column, opt.minFont, opt.dpr].every((n) => Number.isFinite(n) && n > 0)) die('bad option value');
opt.theme = opt.theme || opt.config.theme || 'default';
if (!THEMES.includes(opt.theme)) die(`unknown theme ${opt.theme} (one of ${THEMES.join(', ')})`);
// The page the diagram sits on: GitHub's own canvas colours, so that contrast is judged
// against what the reader sees. Mermaid's SVG is transparent apart from its boxes.
const page = opt.theme === 'dark' ? { bg: '#0d1117', line: '#30363d' } : { bg: '#ffffff', line: '#d0d7de' };
const themeTag = opt.theme === 'default' ? '' : `-${opt.theme}`;

let chromium;
try {
  ({ chromium } = await import('playwright-core'));
} catch {
  die('playwright-core is not installed. Run once:\n  npm_config_cache="$PWD/.npmcache" npm install --no-save playwright-core');
}

const distDir = fileURLToPath(new URL('../node_modules/mermaid/dist/', import.meta.url));
const bundle = ['mermaid.min.js', 'mermaid.js'].map((f) => path.join(distDir, f)).find((f) => fs.existsSync(f));
if (!bundle) die(`no Mermaid bundle in ${distDir}; run: npm install`);
let mermaidVersion = '?';
try { mermaidVersion = JSON.parse(fs.readFileSync(path.join(distDir, '..', 'package.json'), 'utf8')).version; } catch { /* only used in the header line */ }

function collect(file) {
  const lines = fs.readFileSync(file, 'utf8').split('\n');
  const blocks = [];
  let inside = false, buf = [], start = 0;
  lines.forEach((line, idx) => {
    if (/^\s*```mermaid\s*$/.test(line)) { inside = true; buf = []; start = idx + 1; return; }
    if (inside) {
      if (/^\s*```\s*$/.test(line)) { blocks.push({ file, line: start, text: buf.join('\n') }); inside = false; }
      else buf.push(line);
    }
  });
  return blocks;
}

// ---- code that runs inside Chrome (self-contained: Playwright serialises it) ----------

// Render one diagram into #host at its natural size and measure it.
const renderInPage = async ({ id, text, bg, init }) => {
  const firstLine = (e) => String((e && e.message) || e).split('\n')[0];
  const out = { error: null, warnings: [], type: null };
  let markup = null;
  try {
    const p = await mermaid.parse(text);
    out.type = (p && p.diagramType) || null;
    out.warnings = (p && p.warnings) || [];
  } catch (e) {
    out.error = firstLine(e);
  }
  if (!out.error) {
    try { markup = (await mermaid.render(id, text)).svg; } catch (e) { out.error = firstLine(e); }
  }
  if (markup && (/aria-roledescription="error"/.test(markup) || /Syntax error in text/.test(markup))) {
    out.error = out.error || 'Mermaid drew its syntax-error bomb';
  }
  if (!markup) return out;

  // Which line breaks did the author write (<br/>) and which did Mermaid make by wrapping at
  // flowchart.wrappingWidth? Draw the diagram once more with the wrapping out of the way
  // (5000: Mermaid ignores larger values) and compare; cuts[node] = where the author broke.
  const cuts = {};
  try {
    mermaid.initialize({ ...init, flowchart: { ...init.flowchart, wrappingWidth: 5000 } });
    const wide = document.createElement('div');
    wide.innerHTML = (await mermaid.render(`${id}w`, text)).svg;
    for (const g of wide.querySelectorAll('g.node')) {
      let n = 0;
      cuts[g.getAttribute('data-id')] = new Set([...g.querySelectorAll('text > tspan')].map((t) => (n += t.textContent.replace(/\s+/g, '').length)));
    }
  } catch { /* then every break inside Chinese text is reported, which is only a hint */ }
  finally { mermaid.initialize(init); }

  const col = document.getElementById('col');
  const host = document.getElementById('host');
  host.innerHTML = markup;
  const svg = host.querySelector('svg');
  const box = svg.viewBox && svg.viewBox.baseVal;
  const W = box && box.width ? box.width : svg.getBoundingClientRect().width;
  const H = box && box.height ? box.height : svg.getBoundingClientRect().height;
  window.__mm = { svg, col, W, H, maxWidth: svg.style.maxWidth };
  col.className = '';
  col.style.width = `${W}px`;
  svg.setAttribute('width', W);
  svg.setAttribute('height', H);
  svg.style.maxWidth = 'none';
  out.width = W;
  out.height = H;
  out.type = out.type || svg.getAttribute('aria-roledescription');

  const rect = (el) => el.getBoundingClientRect();
  const ink = (el) => {            // where the glyphs of an SVG <text> or an HTML label really are
    const r = document.createRange();
    r.selectNodeContents(el);
    return r.getBoundingClientRect();
  };
  const gap = (inner, outer) => Math.min(inner.left - outer.left, outer.right - inner.right, inner.top - outer.top, outer.bottom - inner.bottom);
  const cjk = /[\u2e80-\u9fff\uff00-\uffef]/;

  const nodes = [...svg.querySelectorAll('g.node')];
  const shapes = [];
  const gaps = [];                // padding between a label and its box; negative = overflow
  const over = [];
  const breaks = [];
  const names = [];
  for (const g of nodes) {
    const shape = [...g.children].find((c) => /^(rect|polygon|path|circle|ellipse)$/.test(c.localName));
    const label = g.querySelector('text') || g.querySelector('foreignObject');
    const nid = g.getAttribute('data-id') || g.id;
    if (shape) shapes.push({ id: nid, r: rect(shape) });
    if (shape && label) {
      const v = gap(ink(label), rect(shape));
      gaps.push(v);
      if (v < -0.5) over.push(`${nid} (${(-v).toFixed(1)} px)`);
    }
    const lines = [...g.querySelectorAll('text > tspan')].map((t) => t.textContent);
    names.push(lines.length ? lines.join(' ').replace(/(?<=[\u2e80-\u9fff\uff00-\uffef]) (?=[\u2e80-\u9fff\uff00-\uffef])/g, '') : (label ? label.textContent.trim() : ''));
    let upTo = 0;                   // letters so far, to tell a <br/> of the author from a wrap
    for (let i = 0; i + 1 < lines.length; i++) {
      upTo += lines[i].replace(/\s+/g, '').length;
      const a = lines[i].trimEnd(), b = lines[i + 1].trimStart();
      if (a && b && cjk.test(a.at(-1)) && cjk.test(b[0]) && !(cuts[nid] && cuts[nid].has(upTo))) breaks.push(`${a.slice(-2).trim()}|${b.slice(0, 2)}`);
    }
  }
  const collide = [];
  for (const gl of svg.querySelectorAll('g.edgeLabel')) {
    const label = gl.querySelector('text') || gl.querySelector('foreignObject');
    const boxEl = [...gl.children].find((c) => c.localName === 'rect') || label;
    if (!label || !boxEl) continue;
    const v = gap(ink(label), rect(boxEl));
    gaps.push(v);
    if (v < -0.5) over.push(`edge label "${label.textContent.trim()}" (${(-v).toFixed(1)} px)`);
    const b = rect(boxEl);
    for (const s of shapes) {
      if (Math.min(b.right, s.r.right) - Math.max(b.left, s.r.left) > 1 && Math.min(b.bottom, s.r.bottom) - Math.max(b.top, s.r.top) > 1) {
        collide.push(`"${label.textContent.trim()}" over ${s.id}`);
      }
    }
  }
  const S = rect(svg);
  out.clip = Math.max(0, ...[...svg.querySelectorAll('g.node, g.edgeLabel, g.edgePaths path')].map((el) => {
    const r = rect(el);
    return Math.max(S.left - r.left, r.right - S.right, S.top - r.top, r.bottom - S.bottom);
  }));
  const fontEl = svg.querySelector('g.node text, g.node foreignObject div, g.node foreignObject span') || svg;
  out.fontPx = parseFloat(getComputedStyle(fontEl).fontSize);
  out.nodes = nodes.length;
  out.edges = svg.querySelectorAll('.edgePaths > *').length;
  out.firstLabel = names[0] || '';
  out.tightest = gaps.length ? Math.min(...gaps) : null;
  out.over = over;
  out.collide = collide;
  out.breaks = breaks;

  // Contrast, WCAG 2.x. Colours come out of getComputedStyle in any CSS syntax (Mermaid 13
  // writes color(srgb ...)), so a canvas turns them into pixels; a colour with alpha is
  // painted over what is behind it.
  const cv = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  const paint = (css, alpha, under) => {
    cv.canvas.width = 1;                          // resets the context
    cv.fillStyle = `rgb(${under})`;
    cv.fillRect(0, 0, 1, 1);
    cv.fillStyle = '#123456';
    cv.fillStyle = css;                           // a colour the canvas cannot read leaves the sentinel
    if (cv.fillStyle === '#123456') throw new Error(`cannot read the colour "${css}"`);
    cv.globalAlpha = Number.isFinite(alpha) ? alpha : 1;
    cv.fillRect(0, 0, 1, 1);
    return [...cv.getImageData(0, 0, 1, 1).data.slice(0, 3)];
  };
  const lum = (c) => {
    const [r, g, b] = c.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const ratio = (a, b) => (Math.max(lum(a), lum(b)) + 0.05) / (Math.min(lum(a), lum(b)) + 0.05);
  const cs = (el) => getComputedStyle(el);
  const alpha = (s, k) => parseFloat(s[k]) * parseFloat(s.opacity);
  const pageRgb = paint(bg, 1, [255, 255, 255]);
  const behind = (el) => {                        // what a label sits on: the nearest box around it, else the page
    for (let g = el.parentElement; g && g !== svg; g = g.parentElement) {
      for (const c of g.children) {
        if (c === el || !/^(rect|polygon|path|circle|ellipse)$/.test(c.localName)) continue;
        const s = cs(c);
        if (s.fill !== 'none' && alpha(s, 'fillOpacity') > 0) return paint(s.fill, alpha(s, 'fillOpacity'), pageRgb);
      }
    }
    return pageRgb;
  };
  const texts = [];
  for (const el of svg.querySelectorAll('text, foreignObject')) {
    const label = [...el.querySelectorAll('tspan')].map((t) => t.textContent.trim()).filter(Boolean).join(' ') || el.textContent.trim();
    if (!label) continue;
    const under = behind(el);
    const s = cs(el.localName === 'text' ? el : el.querySelector('span, div, p') || el);
    const fg = el.localName === 'text' ? paint(s.fill, alpha(s, 'fillOpacity'), under) : paint(s.color, parseFloat(s.opacity), under);
    texts.push({ r: ratio(fg, under), label });
  }
  texts.sort((a, b) => a.r - b.r);
  out.textMin = texts.length ? texts[0].r : null;
  out.textWorst = texts.length ? texts[0].label.replace(/\s+/g, ' ').slice(0, 28) : '';
  const strokes = [];
  for (const el of svg.querySelectorAll('.edgePaths path, g.node > :is(rect, polygon, path, circle, ellipse)')) {
    const s = cs(el);
    if (s.stroke === 'none' || !(parseFloat(s.strokeWidth) > 0)) continue;
    strokes.push(ratio(paint(s.stroke, alpha(s, 'strokeOpacity'), pageRgb), pageRgb));
  }
  out.lineMin = strokes.length ? Math.min(...strokes) : null;
  return out;
};

// Put the diagram into a text column of the given width, the way a Markdown page does.
const columnInPage = ({ column }) => {
  const { svg, col, maxWidth } = window.__mm;
  col.className = 'column';
  col.style.width = `${column}px`;
  svg.setAttribute('width', '100%');
  svg.removeAttribute('height');
  svg.style.maxWidth = maxWidth;
  const r = svg.getBoundingClientRect();
  return { shownW: r.width, shownH: r.height };
};

// Back to natural size (for the natural-size screenshot after the column was measured).
const naturalInPage = () => {
  const { svg, col, W, H } = window.__mm;
  col.className = '';
  col.style.width = `${W}px`;
  svg.setAttribute('width', W);
  svg.setAttribute('height', H);
  svg.style.maxWidth = 'none';
};

// ---- Node side -------------------------------------------------------------------------

const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'render-mermaid-profile-'));
let context;
try {
  context = await chromium.launchPersistentContext(profile, {
    headless: true,
    deviceScaleFactor: opt.dpr,
    viewport: { width: 1000, height: 800 },
    ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : { channel: 'chrome' }),
  });
} catch (e) {
  fs.rmSync(profile, { recursive: true, force: true });
  console.error(`Cannot launch Google Chrome through Playwright: ${String((e && e.message) || e).split('\n')[0]}`);
  console.error('This script only drives the Chrome that is already installed (or $CHROME_PATH) and never downloads a browser.');
  process.exit(2);
}

let failed = 0, hinted = 0, total = 0, crashed = false;
try {
  const tab = context.pages()[0] || (await context.newPage());
  tab.setDefaultTimeout(60000);
  await tab.setContent(`<!doctype html><meta charset="utf-8"><style>
    :root { --bg: ${page.bg}; --line: ${page.line}; }
    html, body { margin: 0; background: var(--bg); }
    #col { display: flex; justify-content: center; padding: 8px; box-sizing: content-box; background: var(--bg); }
    #col.column { box-shadow: inset 0 0 0 1px var(--line); }
    #col svg { display: block; }
  </style><div id="col"><div id="host" style="width:100%;display:flex;justify-content:center"></div></div>`);
  await tab.addScriptTag({ path: bundle });
  const init = { startOnLoad: false, securityLevel: 'strict', ...opt.config, theme: opt.theme };
  const chrome = await tab.evaluate((o) => {
    mermaid.initialize(o);
    return navigator.userAgent.match(/Chrome\/[\d.]+/)?.[0] ?? navigator.userAgent;
  }, init);
  console.log(`${chrome.replace('Chrome/', 'Chrome ')}, Mermaid ${mermaidVersion} (${path.relative(process.cwd(), bundle) || bundle}), theme ${opt.theme} on ${page.bg}, text column ${opt.column} px, min text ${opt.minFont} px\n`);
  if (opt.png) fs.mkdirSync(opt.png, { recursive: true });

  const shoot = async (file, w, h) => {
    await tab.setViewportSize({ width: Math.max(Math.ceil(w) + 40, 240), height: Math.max(Math.ceil(h) + 40, 200) });
    await tab.locator('#col').screenshot({ path: file });
    return file;
  };

  for (const file of files) {
    for (const block of collect(file)) {
      total++;
      const r = await tab.evaluate(renderInPage, { id: `mmd${total}`, text: block.text, bg: page.bg, init });
      const problems = [];
      const hints = [];
      const pngs = [];
      const lines = [];
      lines.push(`${block.file}:${block.line}  ${r.type || 'unknown type'}${r.nodes !== undefined ? `, ${r.nodes} nodes, ${r.edges} edges` : ''}`);
      if (r.firstLabel) lines.push(`  first label   ${r.firstLabel}`);
      if (r.error) {
        problems.push(`Mermaid error: ${r.error}`);
        lines.push(`  mermaid error ${r.error}`);
      } else {
        lines.push('  mermaid error none');
      }
      for (const w of r.warnings) hints.push(`Mermaid warning: ${typeof w === 'string' ? w : JSON.stringify(w)}`);
      if (r.width !== undefined) {
        const scale = Math.min(1, opt.column / r.width);
        const shownText = r.fontPx * scale;
        lines.push(`  natural size  ${r.width.toFixed(1)} x ${r.height.toFixed(1)} px`);
        const tight = r.tightest === null ? 'no labels measured' : `tightest padding ${r.tightest.toFixed(1)} px`;
        lines.push(`  labels        ${r.over.length ? `OVERFLOW ${r.over.join(', ')}` : `inside their boxes, ${tight}`}; ${r.clip > 1 ? `CLIPPED by ${r.clip.toFixed(1)} px` : 'nothing clipped'}; ${r.collide.length ? `OVER A NODE ${r.collide.join(', ')}` : 'no label over a node'}`);
        if (r.over.length) problems.push(`label overflows its box: ${r.over.join(', ')}`);
        if (r.clip > 1) problems.push(`clipped by the SVG edge: ${r.clip.toFixed(1)} px`);
        if (r.collide.length) problems.push(`edge label over a node: ${r.collide.join(', ')}`);
        const lineCr = r.lineMin === null ? 'no lines' : `lines ${r.lineMin.toFixed(1)}:1 on the page`;
        lines.push(`  contrast      ${r.textMin === null ? 'no text' : `text ${r.textMin.toFixed(1)}:1 at worst ("${r.textWorst}")`}, ${lineCr} (floors 4.5 and 3)`);
        if (r.textMin !== null && r.textMin < 4.5) problems.push(`text contrast ${r.textMin.toFixed(2)}:1 < 4.5 ("${r.textWorst}")`);
        if (r.lineMin !== null && r.lineMin < 3) problems.push(`line contrast ${r.lineMin.toFixed(2)}:1 < 3 against the page`);
        const cm = await tab.evaluate(columnInPage, { column: opt.column });
        lines.push(`  in ${opt.column} px col  scale ${(cm.shownW / r.width).toFixed(2)}, shown ${cm.shownW.toFixed(0)} x ${cm.shownH.toFixed(0)} px, text ${shownText.toFixed(1)} px`);
        if (shownText < opt.minFont) problems.push(`text shrinks to ${shownText.toFixed(1)} px in a ${opt.column} px column (min ${opt.minFont})`);
        if (r.breaks.length) hints.push(`${r.breaks.length} automatic line wrap(s) inside Chinese text, e.g. ${[...new Set(r.breaks)].slice(0, 4).join(', ')} (Mermaid cuts Chinese wherever the line is full; put a <br/> at a word boundary)`);
        if (opt.png) {
          const stem = path.join(opt.png, `${path.basename(block.file, path.extname(block.file))}-L${block.line}${themeTag}`);
          pngs.push(await shoot(`${stem}-col${opt.column}.png`, Math.max(cm.shownW, opt.column), cm.shownH));
          await tab.evaluate(naturalInPage);
          pngs.unshift(await shoot(`${stem}.png`, r.width, r.height));
        }
      } else if (opt.png) {
        lines.push('  (nothing was drawn, so no screenshot)');
      }
      for (const h of hints) lines.push(`  hint          ${h}`);
      if (pngs.length) lines.push(`  png           ${pngs.join('  ')}`);
      lines.push(problems.length ? `  => FAIL (${problems.length}): ${problems.join('; ')}` : '  => OK');
      console.log(lines.join('\n') + '\n');
      if (problems.length) failed++;
      else if (hints.length) hinted++;
    }
  }
} catch (e) {                      // the browser or the page broke: not a verdict on the diagrams
  crashed = true;
  console.error(`render_mermaid.mjs stopped: ${String((e && e.message) || e).split('\n')[0]}`);
} finally {
  await context.close().catch(() => {});
  fs.rmSync(profile, { recursive: true, force: true });
}
console.log(`${total} mermaid diagram(s): ${failed} failed, ${hinted} ok with hints`);
process.exit(crashed ? 2 : failed > 0 || total === 0 ? 1 : 0);
