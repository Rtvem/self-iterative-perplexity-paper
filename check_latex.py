#!/usr/bin/env python3
"""Structural & syntactic integrity validator for Princeton LaTeX manuscript (`main.tex` + `references.bib`)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEX_PATH = ROOT / "main.tex"
BIB_PATH = ROOT / "references.bib"


def _strip_comments(text: str) -> str:
    out_lines = []
    for line in text.splitlines():
        # Strip unescaped % comments
        m = re.search(r"(?<!\\)%", line)
        out_lines.append(line[: m.start()] if m else line)
    return "\n".join(out_lines)


def _check_braces_and_envs(clean_tex: str) -> tuple[int, int, list[str]]:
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
    return len(re.findall(r"\\begin\{theorem\}", clean_tex)), len(re.findall(r"\\begin\{proposition\}", clean_tex)), errors


def _check_unescaped_ampersands(clean_tex: str) -> list[str]:
    """Ensure '&' only appears inside tabular/align/matrix environments."""
    allowed_envs = {"tabular", "align", "align*", "aligned", "array", "cases", "pmatrix", "bmatrix"}
    env_stack: list[str] = []
    errors: list[str] = []
    for lineno, line in enumerate(clean_tex.splitlines(), start=1):
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            if m.group(1) == "begin":
                env_stack.append(m.group(2))
            elif env_stack and env_stack[-1] == m.group(2):
                env_stack.pop()
        if not any(e in allowed_envs for e in env_stack):
            # Look for unescaped & outside \url / \texttt
            stripped = re.sub(r"\\&", "", line)
            if "&" in stripped:
                errors.append(f"Line {lineno}: unescaped '&' outside table/align environment: {line.strip()[:90]}")
    return errors


def main() -> int:
    assert TEX_PATH.is_file(), f"Missing {TEX_PATH}"
    assert BIB_PATH.is_file(), f"Missing {BIB_PATH}"

    raw_tex = TEX_PATH.read_text(encoding="utf-8")
    # The standalone papers and the monograph use the same proof sources.
    clean_tex = re.sub(
        r"\\input\{(papers/[\w-]+/[\w-]+)(?:\.tex)?\}",
        lambda match: _strip_comments((ROOT / (match[1] + '.tex')).read_text(encoding="utf-8")),
        _strip_comments(raw_tex),
    )
    raw_bib = BIB_PATH.read_text(encoding="utf-8")

    # 1. Braces, envs, unescaped &, stray Markdown backticks / **bold**
    thm_count, prop_count, errors = _check_braces_and_envs(clean_tex)
    errors.extend(_check_unescaped_ampersands(clean_tex))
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

    # 2. Bibliography citations
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", raw_bib))
    cite_groups = re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", clean_tex)
    used_cites: list[str] = []
    for grp in cite_groups:
        for k in grp.split(","):
            ks = k.strip()
            if ks:
                used_cites.append(ks)
                if ks not in bib_keys:
                    errors.append(f"Missing citation key in references.bib: {ks}")

    # 3. Labels and refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean_tex))
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean_tex)
    for r in refs:
        if r not in labels:
            errors.append(f"Missing \\label for reference: {r}")

    # 4. Figures
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_tex)
    for fig in figs:
        fp = ROOT / fig
        if not fp.is_file():
            errors.append(f"Missing included figure: {fp}")

    # 5. Subsets of LaTeX hygiene
    assert "\\begin{document}" in clean_tex and "\\end{document}" in clean_tex
    assert "\\bibliography{references}" in clean_tex

    if errors:
        print("LATEX_ERRORS_FOUND:")
        for e in errors:
            print(" -", e)
        return 1

    print(
        f"LATEX_STRUCTURAL_CHECK_OK theorems={thm_count} propositions={prop_count} unique_cites={len(set(used_cites))}/{len(bib_keys)} "
        f"total_cite_calls={len(used_cites)} labels={len(labels)} refs={len(refs)} figs={len(figs)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
