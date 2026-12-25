"""Tests for bench/check_docs.py, the Markdown checker for GitHub's renderer.

No torch, no packages: every test writes small Markdown fixtures into a temporary folder,
runs the checker on them in a subprocess with the Python that runs this file, and looks at
the exit status and the output.

    python tests/test_check_docs.py
    python -m pytest tests/test_check_docs.py

CHECK_DOCS=/path/to/check_docs.py runs the same tests against another copy of the checker;
that is how each blind-spot test was shown to fail on the checker it replaced.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = Path(os.environ.get("CHECK_DOCS") or ROOT / "bench" / "check_docs.py")


def run_checker(files: dict[str, str | bytes], args: list[str] | None = None) -> tuple[int, str]:
    """Write ``files`` into a fresh folder and check them; return (exit status, stdout + stderr).

    The checker gets the Markdown files by relative name (the folder is its working
    directory), or exactly ``args`` when given, so problems read "doc.md:3: ...".
    """
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, content in files.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content, encoding="utf-8")
        if args is None:
            args = [name for name in files if name.endswith(".md")]
        proc = subprocess.run(
            [sys.executable, str(CHECKER), *args],
            cwd=folder,
            capture_output=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=120,
        )
    return proc.returncode, (proc.stdout + proc.stderr).decode("utf-8", errors="replace")


def doc(text: str) -> dict[str, str | bytes]:
    """A fixture folder with one file, doc.md; add files with ``doc(text) | {"img.png": PNG}``."""
    return {"doc.md": text}


def passes(files: dict[str, str | bytes], args: list[str] | None = None) -> str:
    code, out = run_checker(files, args)
    assert code == 0, f"expected the checker to pass, exit {code}:\n{out}"
    assert re.search(r"^0 problem\(s\) in \d+ file\(s\)$", out, re.M), out
    return out


def fails(files: dict[str, str | bytes], *expected: str, args: list[str] | None = None) -> str:
    code, out = run_checker(files, args)
    assert code == 1, f"expected exit 1, got {code}; the checker let this through:\n{out}"
    for fragment in expected:
        assert fragment in out, f"expected {fragment!r} in the output:\n{out}"
    return out


PNG = b"\x89PNG fixture"

# ---------------------------------------------------------------------------------------
# a clean document: everything below is valid on GitHub and must pass


CLEAN = r"""# Title

[![build](https://img.shields.io/badge/x-y.svg)](#usage)
[![local](img/badge.svg)](other.md#second-part)
[![licence](https://img.shields.io/badge/licence-MIT.svg)](LICENSE)

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="img/dark.svg 1x, img/light.svg 2x"><img src="img/light.svg" width="100" alt="logo (a|b)"></picture>
</p>

## Usage

| a | b |
|---|---|
| $`\lvert x \rvert`$ | `a\|b` |
| plain | $`\|v\|`$ |

Text with [a link](other.md), an <a href="#usage">html link</a> and <a id="custom-anchor"></a>.
See <a href="#custom-anchor">that anchor</a>, <a href="other.md#second-part">other</a>,
<a href="https://example.com/x">out</a> and <a href="mailto:a@b.c">mail</a>.

Code spans are not links: `[x](missing.md)` and `<img src="missing.png">`.

<!-- <img src="commented-out.png"> -->

| a | b |
|---|---|
| 1 | 2 |
## A heading ends a table

```markdown
| a | b |
|---|---|
| $`|x|`$ | 2 |
[![b](missing.svg)](#nowhere)
<img src="missing.png">
```
"""


def test_clean_fixture_passes() -> None:
    out = passes(
        {
            "doc.md": CLEAN,
            "other.md": "# Other\n\n## Second part\n\ntext\n",
            "img/badge.svg": "<svg/>",
            "img/dark.svg": "<svg/>",
            "img/light.svg": "<svg/>",
            "LICENSE": "MIT",
        },
        args=["doc.md", "other.md"],
    )
    assert "0 problem(s) in 2 file(s)" in out


# ---------------------------------------------------------------------------------------
# 1. tables: GitHub splits a row on every unescaped pipe, code spans and maths included


def test_table_pipe_in_math_fails() -> None:
    out = fails(doc("| a | b |\n|---|---|\n| $`|x|`$ | 2 |\n"), "doc.md:3:", "cell")
    assert "$`|x|`$" in out  # the offending text is shown


def test_table_pipe_in_code_span_fails() -> None:
    fails(doc("| a | b |\n|---|---|\n| `x|y` | 2 |\n"), "doc.md:3:", "3 cell(s)")


def test_table_pipe_in_header_cell_fails() -> None:
    # three header cells against a two-cell delimiter row: GitHub renders no table at all
    fails(doc("| `a|b` | c |\n|---|---|\n| 1 | 2 |\n"), "doc.md:1:", "does not render a table")


def test_table_header_and_delimiter_widths_differ_fails() -> None:
    fails(doc("| a | b | c |\n|---|---|\n| 1 | 2 | 3 |\n"), "doc.md:1:", "3 cell(s)")


def test_table_row_with_too_few_cells_fails() -> None:
    fails(doc("| a | b |\n|---|---|\n| 1 |\n"), "doc.md:3:", "1 cell(s)")


def test_table_row_with_too_many_cells_fails() -> None:
    fails(doc("| a | b |\n|---|---|\n| 1 | 2 | 3 |\n"), "doc.md:3:", "3 cell(s)")


def test_table_paragraph_glued_to_the_table_fails() -> None:
    # without a blank line GitHub makes the sentence a one-cell row of the table
    fails(doc("| a | b |\n|---|---|\n| 1 | 2 |\nThis sentence is glued to the table.\n"), "doc.md:4:")


def test_table_lone_pipe_row_fails() -> None:
    fails(doc("| a | b |\n|---|---|\n| 1 | 2 |\n|\n"), "doc.md:4:", "0 cell(s)")


def test_table_second_table_is_located_correctly() -> None:
    text = "| a | b |\n|---|---|\n| 1 | 2 |\n\ntext\n\n| c | d |\n|---|---|\n| 3 | 4 |\n| $`|y|`$ | 5 |\n"
    out = fails(doc(text), "doc.md:10:")
    assert "doc.md:3:" not in out


def test_table_math_with_lvert_and_escaped_pipe_pass() -> None:
    passes(doc("| a | b |\n|---|---|\n| $`\\lvert x \\rvert`$ | 2 |\n| `x\\|y` | $`\\|v\\|`$ |\n"))


def test_table_without_outer_pipes() -> None:
    passes(doc("a | b\n--- | ---\n1 | 2\n"))
    fails(doc("a | b\n--- | ---\n1 | 2 | 3\n"), "doc.md:3:")


def test_table_single_column_and_alignment_row() -> None:
    passes(doc("| a |\n|---|\n| 1 |\n\n| a | b |\n|:--|--:|\n| 1 | 2 |\n"))


def test_table_inside_fenced_code_is_ignored() -> None:
    fenced = "```\n| a | b |\n|---|---|\n| $`|x|`$ | 2 |\n```\n\n~~~\n| a | b |\n|---|---|\n| 1 |\n~~~\n"
    nested = "````markdown\n```\n| a | b |\n|---|---|\n| `x|y` | 2 |\n```\n````\n"
    passes(doc(fenced + "\n" + nested))


def test_table_inside_block_quote_and_list_is_checked() -> None:
    fails(doc("> | a | b |\n> |---|---|\n> | $`|x|`$ | 2 |\n"), "doc.md:3:")
    fails(doc("- item\n\n  | a | b |\n  |---|---|\n  | 1 | 2 | 3 |\n"), "doc.md:5:")
    passes(doc("> | a | b |\n> |---|---|\n> | 1 | 2 |\n\n- item\n\n  | a | b |\n  |---|---|\n  | 1 | 2 |\n"))


def test_table_header_on_a_list_marker_line() -> None:
    # GitHub starts the table inside the list item; the marker is not a cell
    passes(doc("- | a | b |\n  |---|---|\n  | 1 | 2 |\n"))
    passes(doc("1. | a | b |\n   |---|---|\n   | 1 | 2 |\n"))
    passes(doc("> - | a | b |\n>   |---|---|\n>   | 1 | 2 |\n"))
    fails(doc("- | a | b |\n  |---|---|\n  | 1 | 2 | 3 |\n"), "doc.md:3:")
    fails(doc("1. | a | b |\n   |---|---|\n   | $`|x|`$ | 2 |\n"), "doc.md:3:")
    # a delimiter row at column 0 is not part of the list item: GitHub shows plain text, no table
    fails(doc("- | a | b |\n|---|---|\n| 1 | 2 |\n"), "doc.md:2:", "no header row")


def test_table_header_indented_less_than_the_delimiter_row_is_still_a_table() -> None:
    passes(doc("   | a | b |\n|---|---|\n| 1 | 2 |\n"))


def test_table_ends_at_the_next_block() -> None:
    for after in ("## Heading", "- list item", "1. item", "> quote", "---", "<div>x</div>", "```\ncode\n```"):
        passes(doc(f"| a | b |\n|---|---|\n| 1 | 2 |\n{after}\n"))


def test_table_body_row_that_looks_like_a_delimiter_is_a_row() -> None:
    passes(doc("| a | b |\n|---|---|\n|---|---|\n| 1 | 2 |\n"))


def test_table_delimiter_row_without_header_fails() -> None:
    fails(doc("| a | b |\n\n|---|---|\n| 1 | 2 |\n"), "doc.md:3:", "no header row")


def test_table_setext_heading_is_not_a_table() -> None:
    passes(doc("a | b\n---\ntext\n"))


def test_table_pipe_in_a_link_target_or_attribute_fails() -> None:
    fails(doc("| a | b |\n|---|---|\n| [x](other.md?a|b) | 2 |\n") | {"other.md": "x"}, "doc.md:3:")
    fails(doc('| a | b |\n|---|---|\n| <img alt="a|b"> | 2 |\n'), "doc.md:3:")


# ---------------------------------------------------------------------------------------
# 2. badges: [![alt](img)](target) is a link around an image; both are checked


def test_badge_anchor_missing_fails() -> None:
    fails(doc("[![alt](img.png)](#nope)\n\n# Real heading\n") | {"img.png": PNG}, "doc.md:1:", "#nope")


def test_badge_anchor_present_passes() -> None:
    passes(doc("[![alt](img.png)](#real-heading)\n\n# Real heading\n") | {"img.png": PNG})


def test_badge_image_missing_fails() -> None:
    fails(doc("[![alt](missing.png)](#real)\n\n# Real\n"), "doc.md:1:", "missing.png")


def test_badge_target_file_missing_fails() -> None:
    fails(doc("[![alt](img.png)](nofile.md)\n") | {"img.png": PNG}, "doc.md:1:", "missing link target nofile.md")


def test_badge_target_in_another_file_checks_its_anchor() -> None:
    other = {"other.md": "# Other\n\n## Second part\n", "img.png": PNG}
    passes(doc("[![alt](img.png)](other.md#second-part)\n") | other)
    fails(doc("[![alt](img.png)](other.md#third-part)\n") | other, "doc.md:1:", "#third-part", "other.md")


def test_badges_side_by_side_are_each_checked() -> None:
    text = "[![a](a.png)](#one) [![b](b.png)](#two) [![c](c.png)](#three)\n\n# One\n\n# Three\n"
    out = fails(doc(text) | {"a.png": PNG, "b.png": PNG, "c.png": PNG}, "#two")
    assert "#one" not in out and "#three" not in out


def test_badge_with_title_and_angle_brackets() -> None:
    files = doc('[![a](a.png "A")](<other file.md> "Other")\n') | {"a.png": PNG, "other file.md": "# X\n"}
    passes(files)
    fails(doc("[![a](a.png)](<missing file.md>)\n") | {"a.png": PNG}, "missing file.md")


def test_link_text_with_brackets_and_code() -> None:
    passes(doc("[`a[0]` and [b]](#t)\n\n# T\n"))
    fails(doc("[`a[0]` and [b]](#u)\n\n# T\n"), "#u")


# ---------------------------------------------------------------------------------------
# 3. raw HTML: <img src>, <source srcset>, <a href>


def test_html_img_missing_fails() -> None:
    fails(doc('<img src="missing.png" alt="x">\n'), "doc.md:1:", "missing image target missing.png", "<img src>")


def test_html_img_present_passes() -> None:
    passes(doc('<p align="center"><img src="assets/a.png" width="10"></p>\n') | {"assets/a.png": PNG})


def test_html_source_srcset_missing_fails() -> None:
    text = '<picture><source media="(prefers-color-scheme: dark)" srcset="dark.svg"><img src="light.svg"></picture>\n'
    fails(doc(text) | {"light.svg": "<svg/>"}, "doc.md:1:", "dark.svg", "<source srcset>")


def test_html_srcset_candidates_are_each_checked() -> None:
    text = '<img src="a.png" srcset="a.png 1x, missing@2x.png 2x">\n'
    out = fails(doc(text) | {"a.png": PNG}, "missing@2x.png")
    assert "a.png 1x" not in out
    passes(doc(text) | {"a.png": PNG, "missing@2x.png": PNG})


def test_html_a_href_missing_file_fails() -> None:
    fails(doc('<a href="missing.md">x</a>\n'), "doc.md:1:", "missing link target missing.md", "<a href>")


def test_html_a_href_anchor_is_checked_like_a_markdown_link() -> None:
    fails(doc('<a href="#nope">x</a>\n\n# Real\n'), "doc.md:1:", "#nope")
    passes(doc('<a href="#real">x</a>\n\n# Real\n'))
    fails(doc('<a href="other.md#nope">x</a>\n') | {"other.md": "# Other\n"}, "#nope", "other.md")
    passes(doc('<a href="other.md#other">x</a>\n') | {"other.md": "# Other\n"})


def test_html_id_and_name_are_anchors() -> None:
    passes(doc('<a id="by-id"></a><a name="by-name"></a>\n\n[x](#by-id) [y](#by-name) <a href="#by-id">z</a>\n'))
    fails(doc('<a id="by-id"></a>\n\n[x](#by-other-id)\n'), "#by-other-id")


def test_html_tag_split_over_lines_reports_the_attribute_line() -> None:
    fails(doc('<img\n  src="missing.png"\n  alt="x">\n'), "doc.md:2:", "missing.png")


def test_html_tag_in_a_table_cell_and_a_link() -> None:
    fails(doc('| a | b |\n|---|---|\n| <img src="missing.png"> | 2 |\n'), "doc.md:3:", "missing.png")
    fails(doc('[<img src="missing.png">](#top)\n\n# Top\n'), "missing.png")


def test_html_external_and_special_targets_are_skipped() -> None:
    text = (
        '<img src="https://example.com/a.png"><img src="//cdn.example.com/b.png"><img src="data:image/png;base64,AAAA">\n'
        '<a href="mailto:me@example.com">m</a> <a href="https://example.com">e</a> <a href="#">top</a> <a>no href</a>\n'
        '<img alt="no src"> <a href="">empty</a>\n'
    )
    passes(doc(text))


def test_html_inside_code_fence_comment_and_code_span_is_ignored() -> None:
    text = (
        '```html\n<img src="missing.png">\n```\n\n'
        '<!--\n<img src="missing.png">\n-->\n\n'
        'inline `<img src="missing.png">` and <!-- <a href="missing.md">x</a> --> done\n'
    )
    passes(doc(text))


def test_html_upper_case_tag_and_entity_in_url() -> None:
    fails(doc('<IMG SRC="missing.png">\n'), "missing.png")
    passes(doc('<img src="a.png?x=1&amp;y=2">\n') | {"a.png": PNG})


# ---------------------------------------------------------------------------------------
# 4. the command line and the contract of the output


def test_summary_line_and_exit_status() -> None:
    code, out = run_checker(doc("# Fine\n"))
    assert code == 0 and out.strip() == "0 problem(s) in 1 file(s)", out
    code, out = run_checker(doc("[a](missing.md) and ![b](missing.png)\n"))
    lines = out.rstrip("\n").split("\n")
    assert code == 1
    assert lines[:2] == ["doc.md:1: missing link target missing.md", "doc.md:1: missing image target missing.png"], out
    assert lines[-2:] == ["", "2 problem(s) in 1 file(s)"], out


def test_problem_count_spans_all_files() -> None:
    files = {"a.md": "[x](gone.md)\n", "b.md": "[y](gone.md)\n", "c.md": "# fine\n"}
    out = fails(files, "a.md:1:", "b.md:1:", "2 problem(s) in 3 file(s)")
    assert "c.md" not in out.split("\n\n")[0]


def test_crlf_line_endings_and_a_byte_order_mark() -> None:
    fails({"doc.md": b"| a | b |\r\n|---|---|\r\n| $`|x|`$ | 2 |\r\n"}, "doc.md:3:")
    passes({"doc.md": b"\xef\xbb\xbf# Title\r\n\r\n[x](#title)\r\n\r\n| a | b |\r\n|---|---|\r\n| 1 | 2 |\r\n"})


def test_missing_input_file_is_a_problem_not_a_traceback() -> None:
    out = fails({"doc.md": "# ok\n"}, "nope.md", "problem(s)", args=["doc.md", "nope.md"])
    assert "Traceback" not in out and "2 file(s)" in out


def test_default_files_are_the_two_documents() -> None:
    files = {"README.md": "# R\n\n[a](docs/ARCHITECTURE.md#a)\n", "docs/ARCHITECTURE.md": "# A\n"}
    passes(files, args=[])
    fails({"README.md": "# R\n\n[a](docs/ARCHITECTURE.md#nope)\n", "docs/ARCHITECTURE.md": "# A\n"}, "#nope", args=[])


# ---------------------------------------------------------------------------------------
# the checks that were there before keep working, and the GitHub slug rules are unchanged


def test_missing_link_and_image_targets_still_fail() -> None:
    fails(doc("[a](nofile.md)\n"), "doc.md:1: missing link target nofile.md")
    fails(doc("![a](nofile.png)\n"), "doc.md:1: missing image target nofile.png")


def test_heading_anchors_use_github_slug_rules() -> None:
    headings = "# 1. 概述 · Overview\n\n## `code` and *Emphasis*, v2.0 (beta)\n\n### Ünï_cödé — dash\n"
    links = "[a](#1-概述--overview) [b](#code-and-emphasis-v20-beta) [c](#ünï_cödé--dash)\n"
    passes(doc(headings + links))
    fails(doc(headings + "[a](#1-概述--overviw)\n"), "#1-概述--overviw", "closest: 1-概述--overview")


def test_percent_encoded_anchor_and_file_names() -> None:
    passes(doc("# 概述\n\n[a](#%E6%A6%82%E8%BF%B0) ![b](my%20image.png?raw=true)\n") | {"my image.png": PNG})


def test_unbalanced_math_and_unclosed_math_fence_still_fail() -> None:
    fails(doc("text $`x+1 more\n"), "doc.md:1: unbalanced inline math delimiters")
    fails(doc("```math\nx\n"), "a ```math fence is never closed")
    passes(doc("fine $`x_1`$ and `$HOME`\n\n```math\nx\n```\n"))


def test_en_paragraph_parity_still_checked() -> None:
    fails(doc("中文段落。\n**EN** english right after.\n"), "doc.md:2: **EN** paragraph is not preceded by a blank line")
    passes(doc("中文段落。\n\n**EN** english.\n"))


# ---------------------------------------------------------------------------------------
# further blind spots of the same kind, and guards against false alarms


def test_target_that_differs_only_in_letter_case_fails() -> None:
    # fine on a case-insensitive disk (macOS, Windows), a missing file on GitHub
    fails(doc("![a](logo.png)\n") | {"Logo.png": PNG}, "doc.md:1:", "logo.png")
    fails(doc("[a](Docs/Guide.md)\n") | {"docs/guide.md": "# g\n"}, "Docs/Guide.md")
    passes(doc("![a](Logo.png) [b](docs/guide.md)\n") | {"Logo.png": PNG, "docs/guide.md": "# g\n"})


def test_link_reference_definitions_are_checked_but_footnotes_and_prose_are_not() -> None:
    fails(doc("[a][ref]\n\n[ref]: missing.md\n"), "doc.md:3:", "missing link target missing.md")
    passes(doc("[a][ref]\n\n[ref]: other.md \"Title\"\n[^1]: a footnote\n[1]: Wang et al., 2025\n") | {"other.md": "x"})
    fails(doc("[a][ref]\n\n[ref]: other.md#nope\n") | {"other.md": "# O\n"}, "#nope")


def test_unclosed_html_comment_fails() -> None:
    fails(doc("# T\n\n<!-- never closed\n\n[x](missing.md)\n"), "doc.md:3:", "never closed")
    passes(doc("# T\n\n<!-- closed -->\n\n`<!--` in code and ```<!--``` too\n"))


def test_links_inside_tables_get_the_right_line() -> None:
    out = fails(doc("| a | b |\n|---|---|\n| [x](other.md) | [y](gone.md) |\n") | {"other.md": "x"}, "doc.md:3:", "gone.md")
    assert "other.md" not in out.split("\n\n")[0]


def test_markdown_inside_math_and_code_is_not_a_link() -> None:
    passes(doc("$`[0,1](a)`$ and $`\\left[ x \\right](y)`$ and `[z](nowhere)`\n"))


def test_link_wrapped_over_two_lines_is_still_checked() -> None:
    fails(doc("see [the long\ndescriptive text](gone.md) here\n"), "doc.md:2:", "gone.md")


def test_other_markdown_files_are_indexed_on_demand() -> None:
    files = {"doc.md": "[a](notes/other.md#present) [b](notes/other.md#absent)\n", "notes/other.md": "# Present\n"}
    out = fails(files, "#absent", args=["doc.md"])
    assert "#present" not in out


def test_root_relative_links_start_at_the_repository_root() -> None:
    files = {"docs/doc.md": "[a](/docs/other.md) [b](/docs/gone.md)\n", "docs/other.md": "# O\n", ".git/HEAD": "ref\n"}
    out = fails(files, "gone.md", args=["docs/doc.md"])
    assert "other.md" not in out.split("\n\n")[0], out


# ---------------------------------------------------------------------------------------


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001 - report every failure, then fail once at the end
            failed.append(name)
            print(f"FAIL {name}")
            print("    " + traceback.format_exc().strip().replace("\n", "\n    ")[-1500:])
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed ({CHECKER})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
