// Parse every ```mermaid block of the given Markdown files with Mermaid itself,
// so a diagram that GitHub would refuse is caught here.
//
//   npm install mermaid jsdom
//   node bench/check_mermaid.mjs README.md docs/ARCHITECTURE.md

import fs from 'node:fs';
import { JSDOM } from 'jsdom';

const dom = new JSDOM('<!doctype html><html><body></body></html>', { pretendToBeVisual: true });
globalThis.window = dom.window;
globalThis.document = dom.window.document;
// node >= 21 defines navigator as a getter, so install it as a property instead
Object.defineProperty(globalThis, 'navigator', { value: dom.window.navigator, configurable: true });
globalThis.DOMPurify = undefined;
for (const k of ['Node', 'Element', 'HTMLElement', 'SVGElement', 'MutationObserver', 'getComputedStyle']) {
  if (dom.window[k] !== undefined) globalThis[k] = dom.window[k];
}

const { default: mermaid } = await import('mermaid');
mermaid.initialize({ startOnLoad: false, securityLevel: 'loose' });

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

const files = process.argv.slice(2);
let bad = 0, total = 0;
for (const file of files) {
  for (const block of collect(file)) {
    total++;
    try {
      await mermaid.parse(block.text);
      const dir = block.text.match(/^\s*(flowchart|graph)\s+(\w+)/m);
      if (dir && !['TD', 'TB'].includes(dir[2])) {
        console.log(`${block.file}:${block.line}: flowchart direction ${dir[2]}; TD keeps it inside the text column`);
        bad++;
      }
    } catch (e) {
      bad++;
      console.log(`${block.file}:${block.line}: ${String(e.message || e).split('\n')[0]}`);
    }
  }
}
console.log(`\n${total} mermaid block(s): ${bad} problem(s)`);
process.exit(bad > 0 ? 1 : 0);
