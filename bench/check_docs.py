"""Mechanical checks on the Markdown of this fork, for GitHub's renderer.

Checks, per file:
  anchors   every in-repo heading link resolves to a heading (or to an HTML id or
            name) in the target file, using GitHub's slug rules (lowercase,
            punctuation dropped, spaces to hyphens, CJK kept); a badge
            [![alt](img)](#anchor) is checked twice, on its image and on its target
  images    every image and relative link points at a file that exists, spelled with
            the exact letter case (GitHub is case-sensitive, macOS and Windows are not)
  html      the relative targets of raw <img src>, <source src/srcset>, <a href>
            (and <video>, <audio>) get the same file and anchor checks
  tables    every row of a GFM table has as many cells as its header: GitHub splits a
            row on every unescaped "|", also inside `code` and $`maths`$, and silently
            drops the cells past the header width; write \\| or \\lvert x \\rvert
  math      $`...`$ is balanced and ```math fences are closed
  parity    every "**EN**" paragraph is preceded by a blank line

Fenced code, HTML comments and inline code spans are not looked into.

    python bench/check_docs.py README.md docs/ARCHITECTURE.md

Prints one line per problem, then "N problem(s) in M file(s)"; exits 1 on any problem.
"""

from __future__ import annotations

import html
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
FENCE = re.compile(r"^\s*```")
FENCE_LINE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")

# [text](target "title"): the text may hold one level of nested brackets, so that the
# image of a badge, [![alt](img)](target), is part of the text of its outer link
_TEXT = r"(?:\\.|[^\[\]\\]|\[(?:\\.|[^\[\]\\])*\])*"
INLINE_LINK = re.compile(
    r"(?<!\\)(?P<bang>!?)\[(?P<text>" + _TEXT + r")\]"
    r"\(\s*(?P<target><[^<>\n]*>|(?:[^()\s]|\([^()\s]*\))+)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s*\)"
)
# [label]: target "title" (a link reference definition); [^1]: is a footnote, not a link
REF_DEF = re.compile(
    r"^ {0,3}\[(?!\^)(?:[^\[\]\\]|\\.)+\]:[ \t]*(?P<target><[^<>\n]*>|\S+)"
    r"(?:[ \t]+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?[ \t]*$"
)
# an HTML open tag, as CommonMark spells it (quoted values may hold ">")
HTML_TAG = re.compile(
    r"<(?P<tag>[A-Za-z][A-Za-z0-9-]*)"
    r"(?P<attrs>(?:\s+[^\s\"'<>/=]+(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'=<>`]+))?)*)"
    r"\s*/?>"
)
HTML_ATTR = re.compile(r"([^\s\"'<>/=]+)(?:\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\"'=<>`]+)))?")
# which attribute of which tag points at a file ("image" or "link" only words the message)
HTML_TARGETS = {
    "img": {"src": "image", "srcset": "image"},
    "source": {"src": "image", "srcset": "image"},
    "video": {"src": "image", "poster": "image"},
    "audio": {"src": "image"},
    "a": {"href": "link"},
}
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")  # http:, https:, mailto:, data:, ...
MARKDOWN_SUFFIXES = (".md", ".markdown")

QUOTE = re.compile(r"^ {0,3}>[ ]?")
LIST_MARKER = re.compile(r"^[ ]*(?:[-+*]|\d{1,9}[.)])[ \t]+(?=\S)")
HEADING_START = re.compile(r"#{1,6}(?:[ \t]|$)")
THEMATIC_BREAK = re.compile(r"(?:[-*_][ \t]*){3,}$")
# the lines that open an HTML block (CommonMark's seven kinds): the raw text, not the
# Markdown, of what follows is shown; a line that merely starts with an inline tag does not
_BLOCK_TAGS = (
    "address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|dd|details|dialog|dir|div|dl|dt"
    "|fieldset|figcaption|figure|footer|form|frame|frameset|h[1-6]|head|header|hr|html|iframe|legend|li|link|main|menu"
    "|menuitem|nav|noframes|ol|optgroup|option|p|param|search|section|summary|table|tbody|td|tfoot|th|thead|title|tr"
    "|track|ul"
)
_OPEN_TAG = r"<[A-Za-z][A-Za-z0-9-]*(?:\s+[^\s\"'<>/=]+(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'=<>`]+))?)*\s*/?>"
HTML_BLOCK = "|".join(
    [
        r"<(?:script|pre|style|textarea)(?:[ \t>]|$)",  # 1: raw text up to the closing tag
        r"<!--",  # 2: comment
        r"<\?",  # 3: processing instruction
        r"<![A-Za-z]",  # 4: declaration
        r"<!\[CDATA\[",  # 5
        r"</?(?:" + _BLOCK_TAGS + r")(?:[ \t]|/?>|$)",  # 6: a block-level tag
        r"(?:" + _OPEN_TAG + r"|</[A-Za-z][A-Za-z0-9-]*\s*>)[ \t]*$",  # 7: one whole tag alone on the line
    ]
)
# what ends a table (or opens a new block of text) when it starts a line
BLOCK_START = re.compile(
    "|".join(
        [
            r"#{1,6}(?:[ \t]|$)",  # ATX heading
            r"[-+*](?:[ \t]|$)",  # bullet list item
            r"\d{1,9}[.)](?:[ \t]|$)",  # ordered list item
            r"(?:[-*_][ \t]*){3,}$",  # thematic break
            HTML_BLOCK,
        ]
    ),
    re.IGNORECASE,
)
DELIMITER_CELL = re.compile(r"^[ \t]*:?-+:?[ \t]*$")
ESCAPE_HINT = 'escape it as \\| or use \\lvert and \\rvert'


def slug(text: str) -> str:
    """GitHub's heading anchor: strip inline markup, drop punctuation, spaces to hyphens."""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*?([^*]*)\*\*?", r"\1", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.strip().lower()
    out = []
    for ch in text:
        if ch in " \t":
            out.append("-")
        elif ch == "-" or ch == "_" or ch.isalnum():
            out.append(ch)
        elif unicodedata.category(ch).startswith("L"):
            out.append(ch)
        # everything else (punctuation, ·, ↔, 、, fullwidth marks) is dropped
    return "".join(out)


def read_lines(path: Path) -> list[str]:
    """The lines of a file the way GitHub counts them: split on newlines only."""
    text = path.read_text(encoding="utf-8-sig")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def code_block_mask(lines: list[str]) -> list[bool]:
    """True on lines inside a fenced code block (the fence lines included).

    A fence is three or more backticks or tildes; only a line of the same character,
    at least as long and with nothing after it closes the block again.
    """
    mask = []
    fence = ""  # the run that opened the block; empty outside a block
    for line in lines:
        m = FENCE_LINE.match(line)
        if not fence:
            if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                fence = m.group(1)
                mask.append(True)
            else:
                mask.append(False)
            continue
        mask.append(True)
        if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not m.group(2).strip():
            fence = ""
    return mask


def code_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of every inline code span: a run of N backticks up to the next run of exactly N."""
    spans = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2  # an escaped character, which may be a backtick
            continue
        if ch != "`":
            i += 1
            continue
        j = i
        while j < n and text[j] == "`":
            j += 1
        run = j - i
        k, end = j, -1
        while k < n:
            if text[k] != "`":
                k += 1
                continue
            m = k
            while m < n and text[m] == "`":
                m += 1
            if m - k == run:
                end = m
                break
            k = m
        if end < 0:
            i = j  # no closing run: the backticks are literal
        else:
            spans.append((i, end))
            i = end
    return spans


def blank_code_spans(text: str) -> str:
    """``text`` with every inline code span (so every $`...`$ formula too) replaced by spaces, newlines kept."""
    spans = code_spans(text)
    if not spans:
        return text
    out, pos = [], 0
    for start, end in spans:
        out.append(text[pos:start])
        out.append(re.sub(r"[^\n]", " ", text[start:end]))
        pos = end
    out.append(text[pos:])
    return "".join(out)


def blank_comments(lines: list[str], fenced: list[bool]) -> tuple[list[str], int | None]:
    """The lines with every HTML comment replaced by spaces, and the 1-based line of a comment never closed.

    GitHub shows nothing of a comment, so nothing in it is checked. A ``<!--`` in a code
    span or a fenced block does not open one; an unclosed one swallows the rest of the file.
    """
    out = []
    inside, opened = False, None
    for number, (line, in_code) in enumerate(zip(lines, fenced), start=1):
        if in_code:
            out.append(line)
            continue
        spans = code_spans(line)
        buf, pos = [], 0
        while pos < len(line):
            if inside:
                end = line.find("-->", pos)
                stop = len(line) if end < 0 else end + 3
                buf.append(" " * (stop - pos))
                pos = stop
                inside = end < 0
                continue
            start = line.find("<!--", pos)
            while start >= 0 and any(a <= start < b for a, b in spans):
                start = line.find("<!--", start + 1)
            if start < 0:
                buf.append(line[pos:])
                break
            buf.append(line[pos:start] + "    ")
            pos = start + 4
            inside, opened = True, number
        out.append("".join(buf))
    return out, (opened if inside else None)


def container(line: str) -> tuple[int, str]:
    """(block-quote depth, content) of a line: the ``>`` markers are peeled off, tabs expanded."""
    depth = 0
    while True:
        m = QUOTE.match(line)
        if not m:
            return depth, line.expandtabs(4)
        line = line[m.end():]
        depth += 1


def indent(content: str) -> int:
    return len(content) - len(content.lstrip(" "))


def without_list_marker(content: str) -> str:
    """``content`` with a leading list marker replaced by spaces: "- | a | b |" is a list item holding "| a | b |"."""
    m = LIST_MARKER.match(content)
    return " " * m.end() + content[m.end():] if m else content


def excerpt(line: str, limit: int = 110) -> str:
    line = line.strip()
    return line if len(line) <= limit else line[: limit - 3] + "..."


def split_cells(row: str) -> list[str]:
    """The cells of one table row, split the way GitHub splits it.

    Every "|" ends a cell unless a backslash stands right before it, wherever it is: code
    spans, $`maths`$ and HTML attributes do not protect it. The outer pipes are not cells.
    """
    row = row.strip()
    cells: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(row):
        if row[i] == "\\" and row[i + 1 : i + 2] == "|":
            cur.append("\\|")
            i += 2
            continue
        if row[i] == "|":
            cells.append("".join(cur))
            cur = []
        else:
            cur.append(row[i])
        i += 1
    cells.append("".join(cur))
    if row.startswith("|"):
        del cells[0]
    if row.endswith("|") and not row.endswith("\\|") and cells:
        del cells[-1]
    return cells


def is_delimiter_row(content: str) -> bool:
    """A row of dashes and colons between pipes, like |---|:--:|; a bare --- is a heading underline."""
    if "|" not in content:
        return False
    cells = split_cells(content)
    return bool(cells) and all(DELIMITER_CELL.match(c) for c in cells)


class Table(NamedTuple):
    head: int  # 0-based line indexes
    delim: int
    rows: list[int]


def scan_tables(lines: list[str], fenced: list[bool]) -> tuple[list[Table], list[int]]:
    """The GFM tables outside fenced code, and the delimiter rows that have no header above them.

    A table is a header row, a delimiter row, then every following line up to a blank
    line or the start of another block (a heading, a list item, a quote, HTML, a fence).
    """
    tables: list[Table] = []
    orphans: list[int] = []
    i = 0
    while i < len(lines):
        if fenced[i]:
            i += 1
            continue
        depth, content = container(lines[i])
        if not is_delimiter_row(content):
            i += 1
            continue
        head = None
        if i > 0 and not fenced[i - 1]:
            head_depth, head_content = container(lines[i - 1])
            marker = LIST_MARKER.match(head_content)
            column = marker.end() if marker else 0  # where the text of a list item starts
            head_content = without_list_marker(head_content)
            text = head_content.strip()
            if (
                head_depth == depth
                and text
                and not HEADING_START.match(text)
                and not THEMATIC_BREAK.match(text)
                and indent(content) >= column  # a delimiter row left of the item's text is not part of the item
            ):
                head = i - 1
        if head is None:
            if indent(content) < 4:  # deeper is likely an indented code sample
                orphans.append(i)
            i += 1
            continue
        base = indent(head_content)
        rows = []
        j = i + 1
        while j < len(lines) and not fenced[j]:
            row_depth, row_content = container(lines[j])
            if (
                row_depth != depth
                or not row_content.strip()
                or BLOCK_START.match(row_content.lstrip())
                or indent(row_content) >= base + 4
            ):
                break
            rows.append(j)
            j += 1
        tables.append(Table(head, i, rows))
        i = j
    return tables, orphans


def text_blocks(lines: list[str], fenced: list[bool], table_lines: set[int]) -> list[tuple[int, str]]:
    """(index of the first line, text) of every run of lines that inline syntax can span.

    Blank lines, fences, headings and list items end a run; each table row is a run of its
    own, because GitHub cuts a row into cells before it reads any inline syntax.
    """
    blocks: list[tuple[int, str]] = []
    first = 0
    cur: list[str] = []

    def flush() -> None:
        nonlocal cur
        if cur:
            blocks.append((first, "\n".join(cur)))
        cur = []

    for i, line in enumerate(lines):
        if fenced[i] or not line.strip():
            flush()
            continue
        stripped = container(line)[1].lstrip()
        if i in table_lines or HEADING_START.match(stripped):
            flush()
            blocks.append((i, line))
            continue
        if BLOCK_START.match(stripped):
            flush()
        if not cur:
            first = i
        cur.append(line)
    flush()
    return blocks


def iter_links(text: str, base: int = 0):
    """Yield (is_image, target, offset) for every inline link and image in ``text``.

    The text of a link is searched again, so the image of a badge, [![alt](img)](target),
    yields both its own path and the target of the link around it.
    """
    for m in INLINE_LINK.finditer(text):
        target = m.group("target")
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1]
        yield bool(m.group("bang")), target, base + m.start("target")
        if not m.group("bang"):
            yield from iter_links(m.group("text"), base + m.start("text"))


def iter_tags(text: str):
    """Yield (tag, {attribute: (value, offset)}) for every HTML open tag in ``text``, over line breaks too."""
    for m in HTML_TAG.finditer(text):
        attrs: dict[str, tuple[str, int]] = {}
        for a in HTML_ATTR.finditer(m.group("attrs")):
            value = next((g for g in a.groups()[1:] if g is not None), "")
            attrs.setdefault(a.group(1).lower(), (html.unescape(value), m.start("attrs") + a.start()))
        yield m.group("tag").lower(), attrs


def srcset_urls(value: str) -> list[str]:
    """The URLs of an HTML srcset ("a.png 1x, b.png 2x")."""
    urls = []
    pos, n = 0, len(value)
    while pos < n:
        while pos < n and (value[pos].isspace() or value[pos] == ","):
            pos += 1
        start = pos
        while pos < n and not value[pos].isspace():
            pos += 1
        url = value[start:pos]
        if not url:
            break
        if url.endswith(","):
            url = url.rstrip(",")  # a comma straight after the URL: no descriptor follows
        else:
            depth = 0
            while pos < n:  # skip the descriptors up to the next comma outside parentheses
                ch = value[pos]
                pos += 1
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth = max(0, depth - 1)
                elif ch == "," and depth == 0:
                    break
        if url:
            urls.append(url)
    return urls


def find_root(path: Path) -> Path:
    """The repository root (the folder with .git above ``path``), where a link starting with "/" begins."""
    here = path.resolve().parent
    for parent in [here, *here.parents]:
        if (parent / ".git").exists():
            return parent
    return Path.cwd()


def locate(base: Path, root: Path, target: str) -> tuple[Path | None, bool]:
    """Find a link's file the way GitHub does.

    Returns (path, exact). ``path`` is None when no such file exists; ``exact`` is False when
    it exists only under a spelling that differs in letter case, which a case-insensitive
    disk (macOS, Windows) accepts and GitHub does not.
    """
    cur = (root if target.startswith("/") else base).resolve()
    exact = True
    for part in unquote(target).split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            cur = cur.parent
            continue
        try:
            names = os.listdir(cur)
        except OSError:
            return None, True
        want = unicodedata.normalize("NFC", part)
        hit = next((n for n in names if unicodedata.normalize("NFC", n) == want), None)
        if hit is None:
            hit = next((n for n in names if unicodedata.normalize("NFC", n).casefold() == want.casefold()), None)
            if hit is None:
                return None, True
            exact = False
        cur = cur / hit
    return cur, exact


class Doc:
    """One Markdown file, read once: its lines, what is fenced or commented out, tables, anchors."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.root = find_root(path)
        raw = read_lines(path)
        self.fenced = code_block_mask(raw)
        self.lines, self.open_comment = blank_comments(raw, self.fenced)
        self.tables, self.orphans = scan_tables(self.lines, self.fenced)
        table_lines = {n for t in self.tables for n in (t.head, t.delim, *t.rows)}
        self.blocks = text_blocks(self.lines, self.fenced, table_lines)
        self.anchors = self._anchors()

    def _anchors(self) -> set[str]:
        """Heading slugs, plus the id and name attributes of raw HTML (<a id="x"></a>)."""
        found = set()
        for line, in_code in zip(self.lines, self.fenced):
            m = None if in_code else HEADING.match(line)
            if m:
                found.add(slug(m.group(2)))
        for _first, text in self.blocks:
            for tag, attrs in iter_tags(blank_code_spans(text)):
                for name in ("id", "name") if tag == "a" else ("id",):
                    if name in attrs and attrs[name][0]:
                        found.add(attrs[name][0])
        return found


class Index:
    """Every Markdown file we have had to look into, read on first use, so anchors can be checked in any of them."""

    def __init__(self) -> None:
        self.docs: dict[Path, Doc | None] = {}

    def load(self, path: Path, force: bool = False) -> Doc | None:
        key = path.resolve()
        if key not in self.docs or (force and self.docs[key] is None):
            wanted = force or (key.is_file() and key.suffix.lower() in MARKDOWN_SUFFIXES)
            try:
                self.docs[key] = Doc(path) if wanted else None
            except (OSError, UnicodeDecodeError):
                if force:
                    raise
                self.docs[key] = None
        return self.docs[key]


def check_target(doc: Doc, number: int, raw: str, kind: str, via: str, index: Index, problems: list[str]) -> None:
    """One link, image or HTML target: the file must exist, and a #anchor must be a heading or id in it."""
    target = raw.strip()
    if not target or SCHEME.match(target) or target.startswith("//"):
        return
    path = doc.path
    where = f" ({via})" if via else ""
    file_part, _, anchor = target.partition("#")
    file_part = file_part.partition("?")[0]
    if file_part:
        dest, exact = locate(path.parent, doc.root, file_part)
        if dest is None:
            problems.append(f"{path}:{number}: missing {kind} target {file_part}{where}")
            return
        if not exact:
            try:
                actual = Path(os.path.relpath(dest, path.resolve().parent)).as_posix()
            except ValueError:
                actual = dest.name
            problems.append(
                f"{path}:{number}: {kind} target {file_part} is not spelled like the file on disk ({actual}); "
                f"GitHub is case-sensitive{where}"
            )
            return
    else:
        dest = path.resolve()
    if anchor:
        anchor = unquote(anchor)
        if anchor.startswith("user-content-"):
            anchor = anchor[len("user-content-"):]
        target_doc = index.load(dest)
        if target_doc is None:
            return  # not a Markdown file: nothing to look the anchor up in
        if anchor not in target_doc.anchors:
            close = sorted(s for s in target_doc.anchors if s.startswith(anchor[:12]))
            hint = f"; closest: {close[0]}" if close else ""
            problems.append(f"{path}:{number}: anchor #{anchor} not found in {dest.name}{hint}{where}")


def check_links(doc: Doc, index: Index, problems: list[str]) -> None:
    """Markdown links and images (badges included), link reference definitions, and raw HTML targets."""
    for first, block in doc.blocks:
        text = blank_code_spans(block)
        for is_image, target, offset in iter_links(text):
            number = first + text.count("\n", 0, offset) + 1
            check_target(doc, number, target, "image" if is_image else "link", "", index, problems)
        for tag, attrs in iter_tags(text):
            for attr, kind in HTML_TARGETS.get(tag, {}).items():
                if attr not in attrs:
                    continue
                value, offset = attrs[attr]
                number = first + text.count("\n", 0, offset) + 1
                for url in srcset_urls(value) if attr == "srcset" else [value]:
                    check_target(doc, number, url, kind, f"<{tag} {attr}>", index, problems)
        for k, line in enumerate(text.split("\n")):  # a run of definitions at the top of a block
            m = REF_DEF.match(line)
            if not m:
                break
            target = m.group("target")
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            check_target(doc, first + k + 1, target, "link", "reference definition", index, problems)


def check_tables(doc: Doc, problems: list[str]) -> None:
    """Every row of a table has as many cells as its header, so GitHub renders what was written."""
    path, lines = doc.path, doc.lines
    for table in doc.tables:
        head = split_cells(without_list_marker(container(lines[table.head])[1]))
        delim = split_cells(container(lines[table.delim])[1])
        if len(head) != len(delim):
            problems.append(
                f"{path}:{table.head + 1}: table header has {len(head)} cell(s) but its delimiter row has "
                f"{len(delim)}, so GitHub does not render a table; a \"|\" inside code or maths splits a cell, "
                f"{ESCAPE_HINT}: {excerpt(lines[table.head])}"
            )
            continue
        for j in table.rows:
            count = len(split_cells(container(lines[j])[1]))
            if count == len(head):
                continue
            effect = (
                "GitHub splits on every unescaped \"|\", even inside code and maths, and drops the extra cells; "
                + ESCAPE_HINT
                if count > len(head)
                else "GitHub pads the row with empty cells"
            )
            problems.append(
                f"{path}:{j + 1}: table row has {count} cell(s), the header has {len(head)}: {effect}: "
                f"{excerpt(lines[j])}"
            )
    for i in doc.orphans:
        problems.append(
            f"{path}:{i + 1}: table delimiter row with no header row directly above it, "
            f"so GitHub shows it as plain text: {excerpt(lines[i])}"
        )


def check_math_delimiters(doc: Doc, problems: list[str]) -> None:
    """$`...`$ is balanced and every ```math fence is closed."""
    path = doc.path
    math_open = False
    for i, (line, in_code) in enumerate(zip(doc.lines, doc.fenced), start=1):
        if FENCE.match(line):
            if line.strip().startswith("```math"):
                math_open = True
            elif math_open:
                math_open = False
            continue
        if in_code:
            continue
        # remove the well-formed maths first, then ordinary inline code (`$VAR` is shell,
        # not maths); anything left over is an unbalanced delimiter
        bare = re.sub(r"\$`[^`]*`\$", "", line)
        bare = re.sub(r"`[^`]*`", "", bare)
        if "$`" in bare or "`$" in bare:
            problems.append(f"{path}:{i}: unbalanced inline math delimiters")
    if math_open:
        problems.append(f"{path}: a ```math fence is never closed")


def check_parity(doc: Doc, problems: list[str]) -> None:
    """CN/EN parity: an EN paragraph must start its own paragraph."""
    path, lines = doc.path, doc.lines
    for i, (line, in_code) in enumerate(zip(lines, doc.fenced), start=1):
        if in_code or not line.startswith("**EN**"):
            continue
        if i >= 2 and lines[i - 2].strip() != "":
            problems.append(f"{path}:{i}: **EN** paragraph is not preceded by a blank line")


def check_file(doc: Doc, index: Index, problems: list[str]) -> None:
    check_links(doc, index, problems)
    check_tables(doc, problems)
    check_math_delimiters(doc, problems)
    if doc.open_comment is not None:
        problems.append(f"{doc.path}:{doc.open_comment}: an HTML comment is never closed; GitHub hides the rest of the file")
    check_parity(doc, problems)


def main(argv: list[str]) -> int:
    if any(a in ("-h", "--help") for a in argv[1:]):
        print(__doc__)
        return 0
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # a console that cannot show CJK must not hide the problems
    paths = [Path(p) for p in argv[1:]] or [Path("README.md"), Path("docs/ARCHITECTURE.md")]
    index = Index()
    problems: list[str] = []
    docs = []
    for path in paths:
        try:
            docs.append(index.load(path, force=True))
        except UnicodeDecodeError:
            problems.append(f"{path}: not valid UTF-8")
        except OSError as err:
            problems.append(f"{path}: cannot read the file ({err.strerror or err})")
    for doc in docs:
        check_file(doc, index, problems)

    for p in problems:
        print(p)
    print(f"\n{len(problems)} problem(s) in {len(paths)} file(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
