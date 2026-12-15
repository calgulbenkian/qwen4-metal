#!/usr/bin/env python3
"""Fail-closed arXiv LaTeX source bundler for paper/main.tex.

Generates main.bbl via Tectonic (-k), validates TeX Live pdflatex compatibility,
verifies every referenced figure and generated metric macro, and packages a clean,
deterministic tarball ready for arXiv submission at build/qwen4-metal-arxiv.tar.gz.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper"
FORBIDDEN_PACKAGES = ("fontspec", "unicode-math", "polyglossia", "xeCJK", "luacode")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_comments(tex: str) -> str:
    out: List[str] = []
    for line in tex.splitlines():
        # Strip unescaped % comments.
        m = re.search(r"(?<!\\)%", line)
        out.append(line[: m.start()] if m else line)
    return "\n".join(out)


def validate_tex_sources(main_tex: Path, metrics_tex: Path) -> List[Path]:
    src = main_tex.read_text(encoding="utf-8")
    body = _strip_comments(src)

    for pkg in FORBIDDEN_PACKAGES:
        if re.search(rf"\\usepackage(?:\[[^\]]*\])?\{{[^}}]*\b{re.escape(pkg)}\b[^}}]*\}}", body):
            raise SystemExit(f"FAIL: pdflatex-incompatible package '{pkg}' referenced in {main_tex}")

    if "\\usepackage[T1]{fontenc}" not in body or "\\usepackage[utf8]{inputenc}" not in body:
        raise SystemExit("FAIL: main.tex must declare [T1]{fontenc} and [utf8]{inputenc} for arXiv pdflatex")

    if "\u2014" in body:
        raise SystemExit("FAIL: em dash (U+2014) found in paper/main.tex")

    doc_start = body.find("\\begin{document}")
    if doc_start < 0:
        raise SystemExit("FAIL: missing \\begin{document} in paper/main.tex")
    doc_body = body[doc_start:]
    if "!" in doc_body:
        raise SystemExit("FAIL: exclamation mark found in paper/main.tex document body")

    if not metrics_tex.is_file():
        raise SystemExit(f"FAIL: missing {metrics_tex}; run python3 paper/fill_tables.py first")

    figs: List[Path] = []
    for rel in sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body))):
        p = (PAPER_DIR / rel).resolve()
        try:
            p.relative_to(PAPER_DIR.resolve())
        except ValueError as exc:
            raise SystemExit(f"FAIL: figure path escapes paper/: {rel}") from exc
        if not p.is_file():
            raise SystemExit(f"FAIL: referenced figure missing: {p}")
        figs.append(p)
    if not figs:
        raise SystemExit("FAIL: no figures discovered in paper/main.tex")
    return figs


def build_bundle(out_tar: Path, skip_fill: bool = False) -> None:
    main_tex = PAPER_DIR / "main.tex"
    metrics_tex = PAPER_DIR / "generated_metrics.tex"
    bib_file = PAPER_DIR / "references.bib"

    if not skip_fill:
        subprocess.run([sys.executable, str(PAPER_DIR / "fill_tables.py")], cwd=str(REPO_ROOT), check=True)

    figs = validate_tex_sources(main_tex, metrics_tex)
    if not bib_file.is_file():
        raise SystemExit(f"FAIL: missing {bib_file}")

    tectonic = shutil.which("tectonic")
    if not tectonic:
        raise SystemExit("FAIL: tectonic not found on PATH")

    with tempfile.TemporaryDirectory(prefix="q4m-arxiv-") as tmp:
        tmp_dir = Path(tmp)
        shutil.copy2(main_tex, tmp_dir / "main.tex")
        shutil.copy2(metrics_tex, tmp_dir / "generated_metrics.tex")
        shutil.copy2(bib_file, tmp_dir / "references.bib")
        paper_root = PAPER_DIR.resolve()
        for fig in figs:
            rel = fig.relative_to(paper_root)
            dst = tmp_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fig, dst)

        res = subprocess.run(
            [tectonic, "-k", "--outdir", str(tmp_dir), str(tmp_dir / "main.tex")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode != 0:
            sys.stderr.write(res.stdout + "\n" + res.stderr)
            raise SystemExit(f"FAIL: tectonic build failed with rc={res.returncode}")

        combined_log = res.stdout + "\n" + res.stderr
        for bad in ("Overfull \\hbox", "Reference `", "Citation `", "There were undefined references"):
            if bad in combined_log:
                raise SystemExit(f"FAIL: TeX warning detected in build log: {bad}")

        bbl = tmp_dir / "main.bbl"
        pdf = tmp_dir / "main.pdf"
        if not bbl.is_file() or bbl.stat().st_size == 0:
            raise SystemExit("FAIL: tectonic did not produce a non-empty main.bbl")
        if not pdf.is_file() or pdf.stat().st_size == 0:
            raise SystemExit("FAIL: tectonic did not produce main.pdf")

        pdftotext = shutil.which("pdftotext")
        if not pdftotext:
            raise SystemExit("FAIL: pdftotext not found on PATH; cannot verify compiled PDF text")
        txt = subprocess.check_output([pdftotext, str(pdf), "-"], text=True, errors="replace")
        if "??" in txt:
            raise SystemExit("FAIL: unresolved '??' found in compiled PDF text")
        if "\u2014" in txt:
            raise SystemExit("FAIL: em dash found in compiled PDF text")

        bundle_entries: List[tuple[Path, str]] = [
            (tmp_dir / "main.tex", "main.tex"),
            (tmp_dir / "generated_metrics.tex", "generated_metrics.tex"),
            (bbl, "main.bbl"),
            (tmp_dir / "references.bib", "references.bib"),
        ]
        for fig in figs:
            rel = fig.relative_to(paper_root).as_posix()
            bundle_entries.append((tmp_dir / rel, rel))

        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with out_tar.open("wb") as raw_out:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz:
                with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf:
                    for src_path, arcname in sorted(bundle_entries, key=lambda x: x[1]):
                        ti = tf.gettarinfo(str(src_path), arcname=arcname)
                        ti.uid = 0
                        ti.gid = 0
                        ti.uname = ""
                        ti.gname = ""
                        ti.mtime = 0
                        ti.mode = 0o644
                        with src_path.open("rb") as f:
                            tf.addfile(ti, f)

    print(f"PASS: wrote {out_tar} ({out_tar.stat().st_size} bytes, sha256={_sha256(out_tar)[:16]})")
    for _, arcname in sorted(bundle_entries, key=lambda x: x[1]):
        print(f"  + {arcname}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build fail-closed arXiv source bundle for qwen4-metal paper")
    ap.add_argument("--out", default=str(REPO_ROOT / "build" / "qwen4-metal-arxiv.tar.gz"))
    ap.add_argument("--skip-fill", action="store_true")
    args = ap.parse_args()
    build_bundle(Path(args.out), skip_fill=args.skip_fill)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
