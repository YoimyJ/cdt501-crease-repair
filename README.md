# Suppressing Wide Creases Without Loosening the Audit Contract

Code and experiment records for the individual component of **CDT501 Project — Conservative Photo Restoration with a Change Map** (Group 7, Lingnan University).

The group prototype (`MCR-A`, six stages) removes dust and hairline scratches but only *attenuates* creases wider than about 14 px, because its largest median kernel (15×15) reaches ±7 px and can never cross the ridge. This repository contains one change that fixes that residue, plus the experiments behind it — including two approaches that failed and why.

**The change, IW-WK (Iterated + Width-Gated Wide Kernel), alters two things only, both inside the already-declared `ridge` band:**

1. the group's local rebuild is run **twice** in the band;
2. a **width-gated 31×31 median** is applied with a weight derived from the band's distance transform, so the kernel only widens where the crease is actually wide.

Every pixel outside the band is copied back from the input (`np.where(ridge > 0, ..., pre)`), so the audit contract — zero changed pixels outside the declared mask — holds by construction rather than by luck.

## Headline results (7 crease images, end-to-end six stages + face branch)

| Metric | Group baseline | IW-WK | Delta |
|---|---|---|---|
| In-band residual energy reduction `R_E` | 86.69 % | 91.33 % | +4.64 pt |
| In-band normal-gradient reduction `R_N` | 68.05 % | 73.75 % | +5.71 pt |
| Out-of-mask changed pixels | 0 | 0 | unchanged |
| Changed-pixel ratio (mean, 25-image set) | 0.0596 | 0.0596 | unchanged |

`R_N` improves on 7/7 images (Wilcoxon signed-rank p = 0.0078, Cohen's *d* = 1.53); `R_E` on 6/7 (p = 0.0156, *d* = 0.95). Re-running the group's 25-image evaluation set gives 25/25 audit passes with zero out-of-region pixels in both arms — the change does not damage what the group already handled.

Known costs: in-band ΔE00 p95 rises (c_046 11.85 → 14.35), and the wide kernel cannot tell a cloth fold from a crease, so texture near wear lines softens slightly.

## Repository layout

```
code/
  med_itergate.py          # IW-WK itself: local_rebuild_iterwide(), width_alpha()
  _patch_iterwide.py       # idempotent patch adding --op iterwide to pipeline/step4_repair.py
  step4_repair_mounted.py  # patched step 4 (band detection + median / directional / iterwide)
  run_six_mounted.py       # six-stage driver, writes the 22 artefacts per image
  eval_crease.py           # R_E / R_N, in-band and out-of-band ΔE00, changed-pixel accounting
  crease_ridge.py          # Frangi/Hessian crease detector — kept as a negative result
  directional_fill.py      # directional fill (approach 2) — kept as a negative result
  med_adaptive.py          # adaptive-window median baseline
  make_*.py, tidy_figure_names.py   # figure generation and naming
  experiments/             # parameter sweeps, band-width measurement, diagnostics, regression runs
figures/
  report/                  # the three figures used in the report (group | IW-WK | difference ×8)
  overview/                # 8-candidate grid and two-column comparison sheets
  pairs/                   # per-image 3× side-by-side
logs/                      # run logs: IW validation, Frangi failure record, directional-fill record
```

## Reproducing

Environment used: RTX 3080 Ti 12 GB, Python 3.10, `torch 2.1.0+cu121`, `opencv-python 4.10.0`, `scikit-image 0.25.2`, `numpy 1.26.4`, `scipy 1.15.3`.

```bash
# 1. apply the patch (adds --op iterwide to step 4)
python code/_patch_iterwide.py

# 2. run the six stages, both arms, same inputs
python code/run_six_mounted.py --in <orig_dir> --out out_A  --op median   --face
python code/run_six_mounted.py --in <orig_dir> --out out_IW --op iterwide --face

# 3. metrics
python code/eval_crease.py --a out_A --b out_IW --band ridge
```

The neural branches (Bringing-Old-Photos-Back-to-Life, GFPGAN) and their weights are the group's shared assets and are **not** redistributed here; only the crease operator and the evaluation code are included.

## Negative results kept in the repo

- **Frangi / Hessian detection upgrade** — four rounds of tuning (threshold 90–99.5th percentile, σ 1.5–14, pre-smoothing 0–1.2, two mask post-processings) all failed the same way: door frames enclosed, low-contrast creases missed. Reading the installed `skimage.filters.ridges` source explains it: in the 2-D branch the plate term is constant (so α does nothing) and the response is normalised by the maximum Hessian energy of the scale loop, i.e. by absolute second-derivative energy rather than local contrast. On c_091 the crease band scores 0.08–0.30 while a door frame scores 0.75–1.0.
- **Directional fill** — three implementations, all worse than the isotropic kernel; the premise was wrong, since protecting texture *inside* a band means protecting the damage.

## Attribution

Six-stage pipeline, audit contract, 25-image evaluation set and all baseline numbers are shared work of Group 7 (*你的代码真是肥嘟嘟的*). This repository covers the individual contribution only: band-width measurement, the IW-WK change and its wiring as an optional operator, the parameter sweeps, the seven-image comparison, the 25-image regression and the paired statistics.

If you use this code, please cite the group report:

> Group 7 [你的代码真是肥嘟嘟的]. (2026). *Conservative photo restoration with a change map* [CDT501 group report and prototype, version 1.0; MCR-A six-stage pipeline]. Lingnan University.