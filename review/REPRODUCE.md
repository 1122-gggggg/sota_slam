# Reproducing the additional stereo checks

Run from the repository root in PowerShell. The original paper, tests and result files remain in place. The new summaries and compressed split records live in [bench/results/review](../bench/results/review/). The policy design sequence and limits of the validation are documented in the [local analysis plan](../bench/REVIEW_PROTOCOL.md). A local plan has no external timestamp.

## Quick checks without images, a GPU or model weights

Use the existing .paper-env if present. For a new environment the versions used were Python 3.13.12 and the packages in [requirements.txt](../requirements.txt).

~~~powershell
uv venv --python 3.13.12 .paper-env
uv pip install --python .paper-env\Scripts\python.exe -r requirements.txt
~~~

~~~powershell
$py = '.\.paper-env\Scripts\python.exe'
& $py -m unittest -v
& $py bench\score_limit.py
~~~

The mathematical tests compare the spectral calculation with all column combinations on small matrices, check interval propagation, enumerate deterministic cuts and small audit paths, cross-check the Gaussian integrals and check the saved split aggregates. They do not verify a general mathematical proof.

## Inputs for rebuilding all results

Data, predictions, weights, third-party code and virtual environments are local and excluded from Git. Follow the data and checkpoint licenses. The [S²M² repository](https://github.com/junhong-3dv/s2m2) explains how the public release differs from the benchmark version. No claim of disjoint pretraining data is made.

| Source | File under bench/data | Expected SHA-256 |
|---|---|---|
| [Middlebury v3 Q](https://vision.middlebury.edu/stereo/submit3/) | MiddEval3-data-Q.zip | a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09 |
| [Middlebury v3 Q](https://vision.middlebury.edu/stereo/submit3/) | MiddEval3-GT0-Q.zip | 489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45 |
| [ETH3D two-view](https://www.eth3d.net/datasets) | two_view_training.7z | cb7683a01ba037759f30b5a4f561d302453e20f1f7095cbdc51c8564b218224b |
| [ETH3D two-view](https://www.eth3d.net/datasets) | two_view_training_gt.7z | e440f7ec4444dfd2af33a44495f325a3aed06762432e2419277596ba7dcb9b40 |
| [Mobile 2021 all.zip](https://vision.middlebury.edu/stereo/data/scenes2021/zip/all.zip) | middlebury2021-all.zip | 1b60af93fb33811236470c398ed705bd726f8eacb11507ac5d3b66ad8aea42bb |
| [2006 ThirdSize](https://vision.middlebury.edu/stereo/data/scenes2006/ThirdSize/zip-2views/ALL-2views.zip) | middlebury2006-third.zip | d09a8f6a63cd85a0baf7df48353087f447d3b1a4b40824d95cbd043ac555e665 |
| [S²M²-S](https://huggingface.co/minimok/s2m2/resolve/main/CH128NTR1.pth) | CH128NTR1.pth | 93f7177d8159d6666506df3abb0cdd75473614fab0e39f25e397acade0f9e241 |

Extract both ETH3D archives into bench/data/eth so that each image-pair directory contains im0.png, im1.png, calib.txt, disp0GT.pfm and mask0nocc.png. Keep the other archives zipped. When starting from raw data without the original scene and SG caches, rebuild them first. The original stereo.py also regenerates bench/cache/scenes.json. The original split file bench/results/external_baselines.json supplies the label-target comparison.

~~~powershell
$py = '.\.paper-env\Scripts\python.exe'
& $py -m py7zr x bench\data\two_view_training.7z bench\data\eth
& $py -m py7zr x bench\data\two_view_training_gt.7z bench\data\eth
& $py bench\stereo.py
& $py bench\strong.py
~~~

The following separate CPU environment is needed only to build frozen predictions. Keep the checked-out source unmodified. The loader checks the commit, weight digest, complete model parameters, and the 14 unused tensors in this release.

~~~powershell
git clone https://github.com/junhong-3dv/s2m2.git tmp/iccv/s2m2
git -C tmp/iccv/s2m2 checkout --detach cbb5d169981e3086be1f959db5a8a0f139adcb17
uv venv --python 3.13.12 tmp/iccv/torch-env
$torch = '.\tmp\iccv\torch-env\Scripts\python.exe'
uv pip install --python $torch --torch-backend cpu torch==2.9.1 torchvision==0.24.1 numpy==2.5.5 opencv-python-headless==5.1.0.95
& $torch bench\prepare_native.py --pools MEHT
& $torch bench\prepare_native.py --pools MEH --coarse
~~~

## Experiment order

~~~powershell
$py = '.\.paper-env\Scripts\python.exe'
& $py bench\review_pools.py
& $py bench\review_controls.py --save-splits
& $py bench\review_vision.py --save-splits
& $py bench\guarded_cuts.py --save-splits
& $py bench\oracle_tradeoff.py
& $py bench\expand_candidates.py
& $py bench\ambiguity.py --save-splits
& $py bench\pooled_odds.py --save-splits
& $py bench\review_validation.py --save-splits
& $py bench\review_isolation.py
& $py bench\score_limit.py
& $py -m unittest -v
~~~

- M and E use the original non-occlusion and finite label requirement. H is [Mobile 2021](https://vision.middlebury.edu/stereo/data/scenes2021/) at half scale, using finite left references. T is [Middlebury 2006](https://vision.middlebury.edu/stereo/data/scenes2006/) at one third scale. Use view1 and view5 from the single-exposure package. Divide the nonzero disp1 values by three. The package lacks the offsets needed for a metric depth comparison, so T uses pixel error only.
- Controls use the original eligible-only masks and seeds 41100–41119. All other audits sample the full query grid, including locations with unavailable labels. Such locations do not enter the conditional guarantees. Standard masks use seeds 76100–76119. The selected sensitivity cases use 88200–88299. Do not pool masks as additional scenes. The expanded-candidate comparison uses the common x >= 50 subset for every K. Grid and true-slot counts are recorded separately for each setting.
- In proposals.json the pooled method mixes shared thresholds and targets minimum acceptance. In odds.json and third.json the pooled method uses a single shared cut with common thinning and targets minimum correct recall. Cell and cp certify C. The other four methods in those files certify W. Comparisons use the recorded measured W in each case. The isolation experiment fixes the policy, target and marginal cost of each stream. No error budget is claimed across this collection of experiments.
- For per-mask JSON records, open the corresponding *_splits.json.gz with Python gzip.open in text mode. The primary keys are ds, k, p, alpha, method and seed for the odds experiment. Values are fractions except counts. Fields lower, mincov, mincorrect, pixel_yield, risk, null, fail and lower_fail report the appropriate lower bound, C, W, all-eligible one-pixel yield, maximum conditional error, miss acceptance, constraint failure and coverage-bound failure. Undefined risk is stored as JSON null. Group summaries use the defined denominator for risk, with zero coverage included for deferral.
- All reported probabilities average over independent policy coins. The held-out oracle uses the remaining true labels. The oracle_tradeoff diagnostic instead uses all eligible points before any split. The exact three-cut solver uses O(m² log m) search and is included for comparisons with a deterministic policy. No oracle is used to select a deployable policy.

## Technical note

Use a LaTeX distribution with Latin Modern, AMS, booktabs, geometry, hyperref and TikZ. The PDF output directory is ignored by Git. The source includes the plotted values rounded to three decimal percentage points from the odds and third summaries.

~~~powershell
New-Item -ItemType Directory -Force tmp\pdfs\review, output\pdf | Out-Null
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory=tmp/pdfs/review review/technical_note.tex
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory=tmp/pdfs/review review/technical_note.tex
Copy-Item -LiteralPath tmp\pdfs\review\technical_note.pdf -Destination output\pdf\technical_note.pdf
~~~

## Revised ICCV paper and supplementary PDFs

Generate the four vector figures in `review/paper/fig/`, compile the 8-page main manuscript (`review/paper/main.pdf`, 8 pages main text + 1 page references) and supplementary material (`review/paper/supplement.pdf`), and export the standalone and combined PDFs to `output/pdf/`:

~~~powershell
$py = '.\.paper-env\Scripts\python.exe'
& $py bench\review_figures.py
$env:TEXINPUTS = "$PWD/tmp/tex//;"
Push-Location review\paper
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
bibtex main
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode supplement.tex
bibtex supplement
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode supplement.tex
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode supplement.tex
Remove-Item *.aux, *.log, *.out, *.blg, *.brf, *.synctex.gz, missfont.log -ErrorAction SilentlyContinue
Pop-Location
New-Item -ItemType Directory -Force output\pdf | Out-Null
Copy-Item -LiteralPath review\paper\main.pdf -Destination output\pdf\iccv_paper.pdf -Force
Copy-Item -LiteralPath review\paper\supplement.pdf -Destination output\pdf\iccv_supplement.pdf -Force
& $py -c "import pymupdf; m=pymupdf.open(); [m.insert_pdf(pymupdf.open(p)) for p in ('review/paper/main.pdf','review/paper/supplement.pdf')]; m.save('output/pdf/iccv_paper_with_supplement.pdf')"
~~~
