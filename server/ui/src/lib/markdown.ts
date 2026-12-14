// A small Markdown renderer for hyperparse's output: headings, paragraphs, lists, fenced code, $$ display
// math $$, pipe tables, HTML tables (sanitized), and inline **bold**, *italic*, `code`, ~~strike~~, <u>, <sup>,
// <sub>, $inline math$, and images extracted by the parse (never remote ones). Math is typeset with KaTeX
// when the browser can reach its CDN, shown as raw TeX otherwise.

export type ImageMap = Map<string, string>;  // extracted file name -> data URI

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const attr = (s: string) => esc(s).replace(/"/g, "&quot;");

const ALLOWED = new Set(["TABLE", "THEAD", "TBODY", "TFOOT", "TR", "TH", "TD", "CAPTION", "BR", "B", "STRONG", "I", "EM",
  "U", "S", "DEL", "SUP", "SUB", "CODE", "P", "SPAN", "DIV", "UL", "OL", "LI"]);
const ALLOWED_ATTR = new Set(["colspan", "rowspan"]);

function sanitize(html: string): string {
  const doc = new DOMParser().parseFromString(`<div>${html}</div>`, "text/html");
  const walk = (node: Element) => {
    for (const el of [...node.children]) {
      if (!ALLOWED.has(el.tagName)) {
        el.replaceWith(document.createTextNode(el.textContent ?? ""));
        continue;
      }
      for (const a of [...el.attributes]) if (!ALLOWED_ATTR.has(a.name)) el.removeAttribute(a.name);
      walk(el);
    }
  };
  const root = doc.body.firstElementChild!;
  walk(root);
  return root.innerHTML;
}

function inline(s: string, images: ImageMap): string {
  const slots: string[] = [];
  const keep = (html: string) => {
    slots.push(html);
    return `\u0000${slots.length - 1}\u0000`;
  };
  s = s.replace(/`([^`]+)`/g, (_, c) => keep(`<code>${esc(c)}</code>`));
  s = s.replace(/\$([^$\n]+?)\$/g, (_, t) => keep(`<span class="math-inline" data-tex="${attr(t)}">${esc(t)}</span>`));
  s = s.replace(/<(\/?)(u|sup|sub|br)\s*\/?>/gi, (_, sl, t) => keep(`<${sl}${t.toLowerCase()}>`));
  s = esc(s);
  s = s
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    // CommonMark-ish: the opening * is followed and the closing * preceded by a non-space.
    .replace(/\*(\S(?:[^*\n]*?\S)?)\*/g, "<em>$1</em>")
    .replace(/~~([^~]+)~~/g, "<del>$1</del>")
    .replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (m, alt, src) =>
      images.has(src) ? `<img class="xpic" alt="${alt}" src="${images.get(src)}">` : m)
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" rel="noopener noreferrer" target="_blank">$1</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => slots[+i]);
}

const pipeRow = (line: string) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

// A table of contents as hyperparse writes it ("- 1.1 Reinforcement Learning … 1"): entries with their page numbers
// right-aligned behind a dotted leader, indented by section depth (1 / 1.1 / 1.1.1). null unless most items end
// in a page number.
const PAGE = /^(?:\d{1,4}|[ivxlcdm]+|[IVXLCDM]+)(?:[-–,](?:\d{1,4}|[ivxlcdm]+))*$/;
function tocList(items: string[], images: ImageMap): string | null {
  const rows = items.map((t) => {
    const m = /^(.*?)\s*(?:…\s*)?(\S+)$/.exec(t.trim());
    return m && PAGE.test(m[2]) && m[1] ? { entry: m[1].replace(/\s*…$/, ""), page: m[2] } : { entry: t.trim(), page: "" };
  });
  if (rows.length < 3 || rows.filter((r) => r.page).length * 10 < rows.length * 6) return null;
  const html = rows.map(({ entry, page }) => {
    const num = /^\**(\d+(?:\.\d+)*)\**\s/.exec(entry);
    const depth = num ? Math.min(num[1].split(".").length - 1, 3) : 0;
    const top = depth === 0 ? " toc-top" : "";
    return `<li class="toc-d${depth}${top}"><span class="toc-entry">${inline(entry, images)}</span>` +
      (page ? `<span class="toc-dots"></span><span class="toc-page">${esc(page)}</span>` : "") + "</li>";
  });
  return `<ul class="toc">${html.join("")}</ul>`;
}

export function renderMarkdown(md: string, images: ImageMap): string {
  const lines = md.replace(/\r/g, "").split("\n");
  const out: string[] = [];
  const li = /^\s*([-*+]|\d+[.)])\s+/;
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }
    if (/^```/.test(line)) {
      const buf: string[] = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      out.push(`<pre><code>${esc(buf.join("\n"))}</code></pre>`);
      continue;
    }
    if (/^\s*\$\$/.test(line)) {
      let buf = line.trim().slice(2);
      if (buf.endsWith("$$") && buf.length >= 2) buf = buf.slice(0, -2);
      else {
        i++;
        while (i < lines.length && !lines[i].includes("$$")) buf += "\n" + lines[i++];
        if (i < lines.length) buf += "\n" + lines[i].replace(/\$\$.*/, "");
      }
      i++;
      out.push(`<div class="math-display" data-tex="${attr(buf.trim())}">${esc(buf.trim())}</div>`);
      continue;
    }
    const h = /^(#{1,6})\s+(.*)$/.exec(line);
    if (h) {
      out.push(`<h${h[1].length}>${inline(h[2], images)}</h${h[1].length}>`);
      i++;
      continue;
    }
    if (/^\s*<(table|div|p|ul|ol)\b/i.test(line)) {
      const buf: string[] = [];
      while (i < lines.length && lines[i].trim()) buf.push(lines[i++]);
      out.push(sanitize(buf.join("\n")));
      continue;
    }
    if (/^\s*\|/.test(line) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const head = pipeRow(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(pipeRow(lines[i++]));
      out.push("<table><thead><tr>" + head.map((c) => `<th>${inline(c, images)}</th>`).join("") + "</tr></thead><tbody>" +
        rows.map((r) => "<tr>" + r.map((c) => `<td>${inline(c, images)}</td>`).join("") + "</tr>").join("") + "</tbody></table>");
      continue;
    }
    if (li.test(line)) {
      const ordered = /^\s*\d/.test(line);
      const items: string[] = [];
      while (i < lines.length && li.test(lines[i])) items.push(lines[i++].replace(li, ""));
      const toc = !ordered && tocList(items, images);
      if (toc) {
        out.push(toc);
        continue;
      }
      const tag = ordered ? "ol" : "ul";
      out.push(`<${tag}>` + items.map((t) => `<li>${inline(t, images)}</li>`).join("") + `</${tag}>`);
      continue;
    }
    const buf: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,6}\s|```|\s*\$\$|\s*<table)/i.test(lines[i]) && !li.test(lines[i]))
      buf.push(lines[i++]);
    if (!buf.length) buf.push(lines[i++]);
    // "  \n" (two trailing spaces) is a Markdown line break: hyperparse keeps the author's lines that way
    out.push(`<p>${inline(buf.join("\n"), images).replace(/ {2,}\n/g, "<br>").replace(/\n/g, " ")}</p>`);
  }
  return out.join("\n");
}

// ── KaTeX from the CDN ──
declare global {
  interface Window {
    katex?: { render(tex: string, el: Element, o: object): void };
  }
}
let katex: Promise<boolean> | null = null;
function loadKatex(): Promise<boolean> {
  if (!katex)
    katex = new Promise((resolve) => {
      const base = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/";
      const css = document.createElement("link");
      css.rel = "stylesheet";
      css.href = base + "katex.min.css";
      document.head.appendChild(css);
      const js = document.createElement("script");
      js.src = base + "katex.min.js";
      js.onload = () => resolve(true);
      js.onerror = () => resolve(false);
      document.head.appendChild(js);
    });
  return katex;
}

export async function typesetMath(root: HTMLElement) {
  const nodes = root.querySelectorAll<HTMLElement>(".math-inline, .math-display");
  if (!nodes.length) return;
  const ok = await loadKatex();
  for (const n of nodes) {
    if (n.dataset.done) continue;
    n.dataset.done = "1";
    if (ok && window.katex) {
      try {
        window.katex.render(n.dataset.tex ?? "", n, { displayMode: n.classList.contains("math-display"), throwOnError: false });
        continue;
      } catch {
        /* raw below */
      }
    }
    n.classList.add("math-raw");
  }
}
