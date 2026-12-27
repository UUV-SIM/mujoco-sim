# UUV-SIM at UT27 · Rev10

Read the [Rev10 article](main.pdf) or go to the [current Rev11 article](../rev11/main.pdf).

The [manuscript source](source/main.tex) uses the original figure PDFs.
The hydrodynamics figure has both a [PDF](source/figures/fig03-hydrodynamics.pdf)
and an [editable SVG](source/svg/fig03-hydrodynamics.svg).
The print copy compresses photographs at their original pixel dimensions.
Rebuilding from source restores the original image quality.

## Companion papers

- [Supplementary methods](methods.pdf) — Vehicle loads, propulsion and sensor geometry. [TeX source](source/supplement/methods.tex)
- [Supplementary long replay](long-replay.pdf) — Four replay configurations and their common inputs. [TeX source](source/supplement/long-replay.tex)
- [Replay evidence](evidence.pdf) — A separate summary of replay errors and timings. [TeX source](source/supplement/previous/evidence.tex)
- [Supplementary experiments](experiments.pdf) — Immersion, firmware, transfer and throughput tests. [TeX source](source/supplement/experiments.tex)
- [Supplementary crossflow study](valve-current.pdf) — Valve control under pulses, yaw offsets and steady flow. [TeX source](source/supplement/valve-current/valve-current.tex)

## Build the papers

Use TeX Live with Latin Modern and the LaTeX math, graphics and table packages.
Install IEEEtran separately. The verified build used the official files from
`texlive-publishers` version `2023.20240207-1`. To check your installation,
run `sha256sum "$(kpsewhich IEEEtran.cls)" "$(kpsewhich IEEEtran.bst)"`.

| File | Version | SHA-256 |
| --- | --- | --- |
| `IEEEtran.cls` | 1.8b | `da751920a317ed318b7b5cd7fa585a6cc7d28502d457856382e9be24b10a3bd7` |
| `IEEEtran.bst` | 1.14 | `314f0ece704568faf827011bac498650691b2b5ee06320720830e782416d5a5f` |

Work in a copy of `source/` and keep its subdirectories intact. Run these
commands beside `main.tex`. BibTeX regenerates [main.bbl](source/main.bbl)
from [references.bib](source/references.bib).

```sh
set -e
pdflatex -no-shell-escape main.tex
bibtex main
pdflatex -no-shell-escape main.tex
pdflatex -no-shell-escape main.tex
```

From the same folder, build each supplement beside its TeX file.

```sh
set -e
for file in supplement/methods supplement/long-replay supplement/previous/evidence supplement/experiments supplement/valve-current/valve-current
do
    (
        cd "$(dirname "$file")"
        name=$(basename "$file")
        pdflatex -no-shell-escape "$name.tex"
        pdflatex -no-shell-escape "$name.tex"
    )
done
```
