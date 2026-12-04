#!/usr/bin/env python3
"""Structural & bibliographic integrity check for Paper IV (`compute_optimal_self_iteration/paper/main.tex`)."""

from __future__ import annotations

import re
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"
FIGURES_DIR = (PAPER_DIR.parent / "figures").resolve()


def _strip_comments(text: str) -> str:
    """Strip unescaped LaTeX line comments."""
    out_lines = []
    for line in text.splitlines():
        m = re.search(r"(?<!\\)%", line)
        out_lines.append(line[: m.start()] if m else line)
    return "\n".join(out_lines)


def _check_braces_and_envs(clean_tex: str) -> tuple[int, int, list[str]]:
    """Verify balanced curly braces and LaTeX environments; count theorems and propositions."""
    errors: list[str] = []
    depth = 0
    i = 0
    n = len(clean_tex)
    while i < n:
        ch = clean_tex[i]
        if ch == "\\" and i + 1 < n and clean_tex[i + 1] in ("{", "}", "\\", "%", "&", "$", "_"):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"Negative brace depth at offset {i}")
                break
        i += 1
    if depth != 0:
        errors.append(f"Unbalanced braces at EOF: depth={depth}")

    env_stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean_tex):
        kind, name = m.group(1), m.group(2)
        if kind == "begin":
            env_stack.append(name)
        else:
            if not env_stack:
                errors.append(f"Unexpected \\end{{{name}}} with empty stack")
            elif env_stack[-1] != name:
                errors.append(f"Mismatched environment: expected \\end{{{env_stack[-1]}}}, got \\end{{{name}}}")
            else:
                env_stack.pop()
    if env_stack:
        errors.append(f"Unclosed environments: {env_stack}")
    thm_count = len(re.findall(r"\\begin\{theorem\}", clean_tex))
    prop_count = len(re.findall(r"\\begin\{proposition\}", clean_tex))
    return thm_count, prop_count, errors


def _check_unescaped_ampersands(clean_tex: str) -> list[str]:
    """Flag unescaped '&' outside table/alignment environments."""
    allowed_envs = {"tabular", "tabular*", "align", "align*", "aligned", "array", "cases", "pmatrix", "bmatrix"}
    env_stack: list[str] = []
    errors: list[str] = []
    for lineno, line in enumerate(clean_tex.splitlines(), start=1):
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            if m.group(1) == "begin":
                env_stack.append(m.group(2))
            elif env_stack and env_stack[-1] == m.group(2):
                env_stack.pop()
        if not any(e in allowed_envs for e in env_stack):
            stripped = re.sub(r"\\&", "", line)
            if "&" in stripped:
                errors.append(f"Line {lineno}: unescaped '&' outside table/align: {line.strip()[:90]}")
    return errors


def _parse_bib_keys(raw_bib: str) -> tuple[set[str], list[str]]:
    """Parse BibTeX entry keys and detect any duplicate entry keys."""
    keys = re.findall(r"@\w+\{([^,\s]+)\s*,", raw_bib)
    seen: set[str] = set()
    duplicates: list[str] = []
    for key in keys:
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    return seen, duplicates


def _check_placeholders_and_leaks(clean_tex: str, raw_bib: str) -> list[str]:
    """Detect forbidden TBD/TODO placeholders or local filesystem path leaks."""
    errors: list[str] = []
    leak_patterns = [
        ("TBD/TODO/FIXME", re.compile(r"\b(?:TBD|TODO|FIXME)\b")),
        ("Windows user path", re.compile(r"[A-Za-z]:[\\/]Users[\\/]", re.IGNORECASE)),
        ("Unix home path", re.compile(r"(?:^|\s)(?:/Users/|/home/)")),
        ("Local username leak", re.compile(r"\bchen8\b")),
    ]
    for lineno, line in enumerate(clean_tex.splitlines(), start=1):
        for label, pat in leak_patterns:
            if pat.search(line):
                errors.append(f"Line {lineno} (main.tex): {label} detected: {line.strip()[:90]}")
    for lineno, line in enumerate(raw_bib.splitlines(), start=1):
        for label, pat in leak_patterns:
            if pat.search(line):
                errors.append(f"Line {lineno} (references.bib): {label} detected: {line.strip()[:90]}")
    return errors


def main() -> int:
    """Run all structural, formatting, citation, label, figure-path, and leak checks."""
    assert TEX_PATH.is_file(), f"Missing {TEX_PATH}"
    assert BIB_PATH.is_file(), f"Missing {BIB_PATH}"

    raw_tex = TEX_PATH.read_text(encoding="utf-8")
    clean_tex = _strip_comments(raw_tex)
    raw_bib = BIB_PATH.read_text(encoding="utf-8")

    thm_count, prop_count, errors = _check_braces_and_envs(clean_tex)
    errors.extend(_check_unescaped_ampersands(clean_tex))
    errors.extend(_check_placeholders_and_leaks(clean_tex, raw_bib))

    for lineno, line in enumerate(clean_tex.splitlines(), start=1):
        no_dbl = line.replace("``", "")
        if "`" in no_dbl:
            errors.append(f"Line {lineno}: stray Markdown backtick in LaTeX: {line.strip()[:90]}")
        if "**" in line:
            errors.append(f"Line {lineno}: Markdown **bold** in LaTeX: {line.strip()[:90]}")
        for tm in re.finditer(r"\\texttt\{([^}]+)\}", line):
            inner = re.sub(r"\\_", "", tm.group(1))
            if "_" in inner:
                errors.append(f"Line {lineno}: unescaped '_' inside \\texttt: {tm.group(0)}")

    bib_keys, dup_bib_keys = _parse_bib_keys(raw_bib)
    for dk in dup_bib_keys:
        errors.append(f"Duplicate BibTeX key in references.bib: {dk}")

    cite_groups = re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", clean_tex)
    used_cites: list[str] = []
    for grp in cite_groups:
        for k in grp.split(","):
            ks = k.strip()
            if ks:
                used_cites.append(ks)
                if ks not in bib_keys:
                    errors.append(f"Missing citation key in references.bib: {ks}")

    labels = set(re.findall(r"\\label\{([^}]+)\}", clean_tex))
    refs = re.findall(r"\\(?:eq|auto|c|page)?ref\{([^}]+)\}", clean_tex)
    for r_grp in refs:
        for r in r_grp.split(","):
            rs = r.strip()
            if rs and rs not in labels:
                errors.append(f"Missing \\label for reference: {rs}")

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_tex)
    for fig in figs:
        fp = (PAPER_DIR / fig).resolve()
        if not fp.is_file():
            errors.append(f"Missing included figure: {fp}")
        elif FIGURES_DIR not in fp.parents and fp.parent != FIGURES_DIR:
            errors.append(f"Included figure outside ../figures/: {fig} -> {fp}")

    assert "\\begin{document}" in clean_tex and "\\end{document}" in clean_tex
    assert "\\bibliography{references}" in clean_tex

    if errors:
        print("LATEX_ERRORS_FOUND:")
        for e in errors:
            print(" -", e)
        return 1

    print(
        f"LATEX_STRUCTURAL_CHECK_OK theorems={thm_count} props={prop_count} "
        f"unique_cites={len(set(used_cites))}/{len(bib_keys)} "
        f"total_cite_calls={len(used_cites)} labels={len(labels)} refs={len(refs)} figs={len(figs)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
