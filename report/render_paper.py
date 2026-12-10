"""Turn this paper's Markdown into LaTeX. Compile the result beside the Markdown and figures."""
import argparse
import re
from pathlib import Path

SPECIAL = {
    "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&", "_": r"\_", "{": r"\{", "}": r"\}",
    "−": r"\ensuremath{-}", "–": "--", "—": "---", "§": r"\S{}", "·": r"\textperiodcentered{}",
    "’": "'", "“": "``", "”": "''",
}
TOKENS = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)|\[(\d+)\]|`([^`]+)`|\*\*([^*]+)\*\*|\b(Table|Figure) (\d+)\b")


def escaped(value):
    return "".join(SPECIAL.get(char, char) for char in value)


def inline(value):
    out = []
    end = 0
    for m in TOKENS.finditer(value):
        out.append(escaped(value[end:m.start()]))
        label, url, citation, code, bold, kind, number = m.groups()
        if url:
            out.append(r"\href{" + url.replace("%", r"\%") + "}{" + escaped(label) + "}")
        elif citation:
            out.append(r"\cite{r" + citation + "}")
        elif code:
            out.append(r"\texttt{" + escaped(code) + "}")
        elif bold:
            out.append(r"\textbf{" + escaped(bold) + "}")
        else:
            tag = "tab" if kind == "Table" else "fig"
            out.append(kind + r"~\ref{" + tag + ":" + number + "}")
        end = m.end()
    out.append(escaped(value[end:]))
    return "".join(out)


def caption(block, kind):
    pattern = r"\*" + kind + r" (\d+)\. (.+)\*"
    match = re.fullmatch(pattern, block)
    if match is None:
        raise ValueError(f"missing {kind.lower()} caption after float")
    n, text = match.groups()
    label = ("tab" if kind == "Table" else "fig") + ":" + n
    return r"\caption{" + inline(text) + r"}\label{" + label + "}"


def table(block, description):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in block.splitlines()]
    assert len(rows) >= 3 and all(len(row) == len(rows[0]) for row in rows)
    header, body = rows[0], rows[2:]
    # Text columns wrap. Short numerical columns remain right-aligned.
    if len(header) == 5:
        layout = r"@{}>{\raggedright\arraybackslash}p{0.20\linewidth}*{4}{>{\raggedleft\arraybackslash}X}@{}"
    else:
        layout = r"@{}>{\raggedright\arraybackslash}X" + "r" * (len(header) - 1) + "@{}"
    lines = [r"\begin{table}[htbp]", description, r"\centering\small\setlength{\tabcolsep}{4pt}",
             r"\begin{tabularx}{\linewidth}{" + layout + "}", r"\toprule",
             " & ".join(r"\textbf{" + inline(cell) + "}" for cell in header) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(inline, row)) + r" \\" for row in body)
    return "\n".join(lines + [r"\bottomrule", r"\end{tabularx}", r"\end{table}"])


PREAMBLE = r"""\documentclass{article}
\usepackage[preprint,nonatbib]{neurips_2026}
\usepackage[T1]{fontenc}
\usepackage{booktabs,tabularx,array,graphicx,amsmath,placeins,xcolor}
\usepackage[font=small,labelfont=bf,labelsep=period]{caption}
\usepackage[colorlinks=true,allcolors=blue!45!black]{hyperref}
\urlstyle{same}
\makeatletter
\renewcommand{\@noticestring}{MIT 6.5940 course project, Fall 2026.}
\makeatother
\hyphenation{pre-fill inter-leav-ing Wiki-Text}
"""


def render(source, dest):
    blocks = source.read_text().strip().split("\n\n")
    title, authors, course, abstract = blocks[:4]
    assert title.startswith("# ") and abstract.startswith("**Abstract.** ")
    names = authors.split(" · ")
    out = [PREAMBLE, r"\title{" + inline(title[2:]) + "}",
           r"\author{" + r"\quad ".join(map(escaped, names)) + r" \\ " + inline(course) + "}",
           r"\hypersetup{pdftitle={" + escaped(title[2:]) + "},pdfauthor={" + ", ".join(names) + "}}",
           r"\begin{document}",r"\maketitle",r"\begin{abstract}",inline(abstract.removeprefix("**Abstract.** ")),r"\end{abstract}"]
    it = iter(blocks[4:])
    bibliography = False
    for block in it:
        if block == "## References":
            out += [r"\FloatBarrier", r"\begin{thebibliography}{10}\small\raggedright\setlength{\itemsep}{2pt}"]
            bibliography = True
        elif bibliography:
            n, text = re.fullmatch(r"\[(\d+)\] (.+)",block).groups()
            out.append(r"\bibitem{r" + n + "} " + inline(text))
        elif block.startswith("### "):
            out.append(r"\subsection{" + inline(block[4:]) + "}")
        elif block.startswith("## "):
            barrier = "" if block == "## Introduction" else r"\FloatBarrier"
            out.append(barrier + r"\section{" + inline(block[3:]) + "}")
        elif block.startswith("|"):
            out.append(table(block, caption(next(it), "Table")))
        elif block.startswith("!["):
            match = re.fullmatch(r"!\[[^\]]+\]\((figures/[\w.-]+)\)", block)
            if match is None:
                raise ValueError(f"malformed figure: {block}")
            out.extend([r"\begin{figure}[htbp]\centering",
                        r"\includegraphics[width=0.97\linewidth]{" + match[1] + "}",
                        caption(next(it), "Figure"), r"\end{figure}"])
        else:
            out.append(inline(block))
    assert bibliography
    out += [r"\end{thebibliography}", r"\end{document}"]
    dest.write_text("\n\n".join(out) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("markdown", type=Path)
    cli.add_argument("tex", type=Path)
    args = cli.parse_args()
    render(args.markdown, args.tex)
