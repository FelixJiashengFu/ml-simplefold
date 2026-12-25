// Typeset every formula of the given Markdown files with MathJax and report
// errors and the rendered width, so nothing breaks or overflows on GitHub.
//
// GitHub's Markdown math: inline is $`...`$ and display is a ```math fence.
//
//   npm install mathjax-full
//   node bench/check_math.mjs README.md docs/ARCHITECTURE.md
//
// Reported, each with file:line and the TeX, and each making the exit status 1:
//   - a TeX error: a syntax error, or a macro MathJax does not know (\foo)
//   - a display formula wider than MAX_DISPLAY_EX
//   - an inline formula wider than MAX_INLINE_EX

import fs from 'node:fs';
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';

// Widths are in ex, the x-height of the MathJax font (about half a line of text high).
// GitHub renders display maths in the file's text column; past about 95ex a display
// formula starts to overflow on a normal screen.
const MAX_DISPLAY_EX = 95;
// GitHub does not wrap inline maths, so an inline formula wider than about 50ex cannot
// share its line with the text around it and pushes the line out of the column.
const MAX_INLINE_EX = 50;

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
// 'noundefined' and 'noerrors' turn an unknown macro into red text instead of an
// error, and 'newcommand' would let \newcommand through (not allowed here), so
// leave all three out and let such formulas fail loudly.
const packages = AllPackages.filter((p) => !['noundefined', 'noerrors', 'newcommand'].includes(p));
const tex = new TeX({ packages });
const svg = new SVG({ fontCache: 'none' });
const doc = mathjax.document('', { InputJax: tex, OutputJax: svg });

// A fence opens with three or more backticks or tildes (a backtick fence takes no backtick
// in its info string) and closes with the same character, at least as many, and nothing else.
const FENCE = /^\s*(`{3,}|~{3,})(.*)$/;
const opens = (m) => m && !(m[1][0] === '`' && m[2].includes('`'));
const closes = (m, open) => m && m[1][0] === open[0] && m[1].length >= open.length && m[2].trim() === '';

function collect(file) {
  const lines = fs.readFileSync(file, 'utf8').split('\n');
  const items = [];
  let mathFence = '', fence = '', buf = [], start = 0;
  lines.forEach((line, idx) => {
    const n = idx + 1;
    const m = line.match(FENCE);
    if (mathFence) {  // inside a ```math block
      if (closes(m, mathFence)) {
        items.push({ file, line: start, display: true, tex: buf.join('\n') });
        mathFence = '';
      } else buf.push(line);
      return;
    }
    if (fence) {  // inside any other fenced block: no formulas there
      if (closes(m, fence)) fence = '';
      return;
    }
    if (opens(m)) {
      if (m[1][0] === '`' && /^\s*math\s*$/.test(m[2])) { mathFence = m[1]; buf = []; start = n; }
      else fence = m[1];
      return;
    }
    for (const f of line.matchAll(/\$`([^`]+)`\$/g)) {
      items.push({ file, line: n, display: false, tex: f[1] });
    }
  });
  if (mathFence) items.push({ file, line: start, display: true, tex: buf.join('\n'), unclosed: true });
  return items;
}

const snippet = (t) => {
  const flat = t.replace(/\n/g, ' ');
  return flat.length > 160 ? flat.slice(0, 160) + '...' : flat;
};

const files = process.argv.slice(2);
if (files.length === 0) { console.error('usage: node bench/check_math.mjs <file.md> ...'); process.exit(2); }

let errors = 0, wideDisplay = 0, wideInline = 0, total = 0;
for (const file of files) {
  let items;
  try {
    items = collect(file);
  } catch (e) {
    errors++;
    console.log(`${file}: cannot read the file (${e.message})`);
    continue;
  }
  for (const item of items) {
    total++;
    if (item.unclosed) {
      errors++;
      console.log(`${item.file}:${item.line}: a \`\`\`math fence is never closed`);
      console.log(`    ${snippet(item.tex)}`);
      continue;
    }
    try {
      const node = doc.convert(item.tex, { display: item.display });
      const out = adaptor.outerHTML(node);
      const bad = out.match(/data-mjx-error="([^"]*)"/) || out.match(/merror/);
      if (bad) {
        errors++;
        const msg = out.match(/data-mjx-error="([^"]*)"/);
        console.log(`${item.file}:${item.line}: TeX error${msg ? ': ' + msg[1] : ''}`);
        console.log(`    ${snippet(item.tex)}`);
        continue;
      }
      const w = out.match(/width="([\d.]+)ex"/);
      if (!w) {
        errors++;
        console.log(`${item.file}:${item.line}: could not read the width of the typeset formula`);
        console.log(`    ${snippet(item.tex)}`);
        continue;
      }
      const ex = Number(w[1]);
      const limit = item.display ? MAX_DISPLAY_EX : MAX_INLINE_EX;
      if (ex > limit) {
        if (item.display) wideDisplay++; else wideInline++;
        console.log(`${item.file}:${item.line}: ${item.display ? 'display' : 'inline'} formula is ${ex.toFixed(0)}ex wide (over ${limit}ex)`);
        console.log(`    ${snippet(item.tex)}`);
      }
    } catch (e) {
      errors++;
      console.log(`${item.file}:${item.line}: ${e.message}`);
      console.log(`    ${snippet(item.tex)}`);
    }
  }
}
console.log(
  `\n${total} formula(s): ${errors} error(s), ${wideDisplay} display too wide (over ${MAX_DISPLAY_EX}ex), ` +
  `${wideInline} inline too wide (over ${MAX_INLINE_EX}ex)`,
);
process.exit(errors + wideDisplay + wideInline > 0 ? 1 : 0);
