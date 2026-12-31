"""Build the final report PDF from the section files in report/.

Joins the team's sections into one document, shortens the long tables to fit the
20-page limit and runs pandoc. Needs pandoc and xelatex. From the repository root:

    python report/final/build.py

writes report/final_report.pdf. With --md-only it writes only build/report/report.md.
"""

import argparse
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# report figures that are copied as they are
REPORT_FIGURES = [
    "env_frames.png",
    "outage_schedules.png",
    "prediction_pr_curves.png",
    "success_differences.png",
    "collision_heatmaps.png",
    "deadline_heatmaps.png",
]
# figures made only for this report: cropped panels and the rendered architecture diagram
OWN_FIGURES = {
    "success_heatmaps_six.png": "success_heatmaps_six.png",
    "learned_architecture.png": "learned_architecture.png",
    "learning_curves_top.png": "learning_curves.png",
}
# image widths for figures that should not use the default
WIDTHS = {
    "heatmaps": "44%",
    "env_frames": "28%",
    "success_differences": "54%",
    "pilot": "50%",
    "learning_curves": "50%",
    "outage_schedules": "52%",
}
PANDOC_VARS = [
    "mainfont=Liberation Sans",  # same letter widths as Arial
    "monofont=Liberation Mono",
    "fontsize=12pt",
    "geometry:margin=1in",
    "colorlinks=true",
    "linkcolor=black",
    "urlcolor=blue",
]


def read(path):
    return (REPO / path).read_text(encoding="utf-8")


def text(name):
    """A short text piece written for this report (report/final/text/)."""
    return (HERE / "text" / name).read_text(encoding="utf-8").strip()


def shift(md, by):
    """Demote every heading by `by` levels."""
    return re.sub(r"^(#{1,6}) ", lambda m: "#" * (len(m.group(1)) + by) + " ", md, flags=re.M)


def section(md, start, stop=None):
    """Text from the heading line `start` up to (not including) the heading line `stop`."""
    lines = md.splitlines(keepends=True)
    i = next(k for k, line in enumerate(lines) if line.strip() == start)
    j = len(lines)
    if stop:
        j = next(k for k in range(i + 1, len(lines)) if lines[k].strip() == stop)
    return "".join(lines[i:j]).rstrip() + "\n\n"


def drop_first_heading(md):
    return re.sub(r"\A#{1,6} .*\n+", "", md)


def image_width(m):
    alt, path, attrs = m.group(1), m.group(2), m.group(3)
    if attrs:
        return m.group(0)
    width = next((w for key, w in WIDTHS.items() if key in path), "66%")
    return f"![{alt}]({path}){{width={width}}}"


def clean(md):
    # Keep Pandoc from interpreting the stars in two A* names as emphasis.
    md = md.replace("A*", r"A\*")
    # an image followed by its own italic "*Figure N. ...*" paragraph: keep one caption
    md = re.sub(
        r"!\[[^\]]*\]\(([^)]+)\)(\{[^}]*\})?\n\n\*Figure [A-Z]?\d+\. (.+?)\*\n",
        lambda m: f"![{m.group(3)}]({m.group(1)}){m.group(2) or ''}\n",
        md,
    )
    # the mermaid diagram becomes its rendered figure
    arch = f"![{text('architecture_caption.txt')}](figures/learned_architecture.png){{width=60%}}"
    md = re.sub(r"```mermaid.*?```", lambda _: arch, md, flags=re.S)
    # links to other report files or folders become plain text
    md = re.sub(r"\[([^\]]+)\]\((?!https?://)[^)]*\.md(#[^)]*)?\)", r"\1", md)
    md = re.sub(
        r"\[([^\]]+)\]\((?!https?://)figures/([^)]+\.csv)\)",
        r"\1 (`report/figures/\2` in the repository)",
        md,
    )
    md = re.sub(r"\[([^\]]+)\]\((?!https?://)figures/?\)", r"\1 (`report/figures/`)", md)
    md = md.replace("](../docs/pilot/pilot.png)", "](figures/pilot.png)")
    # one-letter variables in code spans become italics
    md = re.sub(r"`([A-Za-z])`", r"*\1*", md)
    md = re.sub(r"`([a-z])_t`", r"*\1*~*t*~", md)
    md = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)(\{[^}]*\})?", image_width, md)
    md = md.replace("\n---\n", "\n")
    return md.replace("∈", "$\\in$")


def introduction(overview):
    intro = section(overview, "# Project overview", "# Problem formulation")
    intro = intro.replace("# Project overview", "# Introduction", 1)
    intro = intro[: intro.index("## Contributions")]
    m = re.search(r"## Methods compared\n.*?(?=\Z)", intro, flags=re.S)
    return intro[: m.start()] + "## Methods compared\n\n" + text("methods_compared.md") + "\n\n"


def environment(overview):
    env = section(overview, "# Environment", "# Appendix A. Calibration pilot")
    settings = "## Final settings\n\n" + text("final_settings.md") + "\n\n"
    return re.sub(r"## Final settings\n.*", lambda _: settings, env, flags=re.S)


def learned_methods():
    md = read("report/methodology_learned.md")
    md = re.sub(
        r"\| Hyperparameter \| Search space \|.*?\n\n",
        lambda _: text("search_space.md") + "\n\n",
        md,
        flags=re.S,
    )
    md = re.sub(
        r"\| Method \| LR \| Entropy coefficient.*?\n\n",
        lambda _: text("tuned_settings.md") + "\n\n",
        md,
        flags=re.S,
    )
    md = re.sub(r"\n\| Method \| Final-run wall time.*?(\n\n|\Z)", "\n\n", md, flags=re.S)
    return "## Learned methods\n\n" + shift(drop_first_heading(md), 1)


def navigation():
    nav = drop_first_heading(read("report/results_navigation.md"))
    cut = "## Additional outcomes and reproduction"
    if cut in nav:
        nav = nav[: nav.index(cut)]
    for figure in ("Overall success", "Scattered versus consecutive", "Success without outages"):
        nav = re.sub(rf"!\[{figure}[^\n]*\n", "", nav)
    nav = re.sub(
        r"Each run covered the same 100 test bases.*?Percentages are rounded independently\.",
        lambda _: text("navigation_note.md"),
        nav,
        flags=re.S,
    )
    heatmap = f"![{text('heatmap_caption.txt')}](figures/success_heatmaps_six.png){{width=62%}}\n"
    nav = re.sub(r"!\[Success for each duration[^\n]*\n", lambda _: heatmap, nav)
    nav = nav.replace("## When did prediction help?", "## Outage length and rule adherence", 1)
    return "## Navigation on the held-out test set\n\n" + shift(nav, 1)


def data_efficiency():
    md = drop_first_heading(read("report/results_data_efficiency.md"))
    md = re.sub(r"\| Method \| Seed \|.*?\n\n", "| Method | Seed |\n\n", md, count=1, flags=re.S)
    md = re.sub(r"\| Seed \| Method 3 minus.*?\n\n", "", md, flags=re.S)
    md = re.sub(r"Run `python scripts/learning_curves.py[^\n]*\n?", "", md)
    curves = f"![{text('learning_curves_caption.txt')}](figures/learning_curves.png)"
    md = md.replace("| Method | Seed |\n\n", curves + "\n\n", 1)
    return "## Validation data efficiency\n\n" + shift(md, 1)


def prediction_quality():
    # condensed for the page limit; the full version is report/results_prediction.md
    md = (HERE / "prediction.md").read_text(encoding="utf-8")
    md = md.replace("](../figures/", "](figures/")  # repo-relative link, build-relative path
    md = re.sub(r"\| Method 3 seed \| AP \(all\).*?\n\n", "", md, flags=re.S)
    md = re.sub(r"Run `python scripts/prediction_quality.py`[^\n]*\n?", "", md)
    return "## Prediction quality\n\n" + shift(md, 1)


def assemble():
    overview = read("report/overview_problem_environment.md")
    planner = section(
        read("report/planner_and_results.md"),
        "# Motion prediction and planning",
        "# Navigation results",
    )
    parts = [
        introduction(overview),
        section(overview, "# Problem formulation", "# Environment"),
        environment(overview),
        "# Methods\n\n" + text("methods_intro.md") + "\n\n",
        learned_methods(),
        "## Motion-predicting planner\n\n" + shift(drop_first_heading(planner), 1),
        "# Results\n\n",
        navigation(),
        data_efficiency(),
        prediction_quality(),
        read("report/discussion.md"),
        # appendices; the pilot is condensed, the full version is in the overview file
        "\\appendix\n\n" + (HERE / "pilot.md").read_text(encoding="utf-8"),
        (HERE / "team.md").read_text(encoding="utf-8"),
    ]
    body = clean("\n\n".join(p.strip("\n") for p in parts) + "\n")
    front = (HERE / "front.md").read_text(encoding="utf-8")
    refs = (HERE / "back.md").read_text(encoding="utf-8")
    return front + body + "\n\\newpage\n" + refs


def copy_figures(out):
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for name in REPORT_FIGURES:
        shutil.copy(REPO / "report" / "figures" / name, figures / name)
    shutil.copy(REPO / "docs" / "pilot" / "pilot.png", figures / "pilot.png")
    for source, target in OWN_FIGURES.items():
        shutil.copy(HERE / "figures" / source, figures / target)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(REPO / "build" / "report"), help="working folder")
    parser.add_argument("--md-only", action="store_true", help="write the markdown, skip the PDF")
    args = parser.parse_args()
    out = Path(args.out)
    copy_figures(out)
    md = assemble()
    (out / "report.md").write_text(md, encoding="utf-8")
    print("wrote", out / "report.md", len(md.split()), "words")
    if args.md_only:
        return
    pdf = REPO / "report" / "final_report.pdf"
    cmd = ["pandoc", "report.md", "-f", "markdown-auto_identifiers", "-o", str(pdf)]
    cmd += ["--pdf-engine=xelatex", "--number-sections", "-H", str(HERE / "header.tex")]
    cmd += [arg for var in PANDOC_VARS for arg in ("-V", var)]
    subprocess.run(cmd + ["--resource-path=."], cwd=out, check=True)
    print("wrote", pdf)


if __name__ == "__main__":
    main()
