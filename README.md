# How much of levodopa's effect on beta oscillations can reach the cortex?

A whole-brain neural mass model of Parkinson's disease, tested with subthalamic (STN) and cortical recordings made
OFF and ON levodopa.

Tanvir Hasib (1), Parameswari Shunmugam (2), Kalai Arasu Muthusamy (3), Vijayakumar Vengadasalam (1, corresponding author).
(1) Centre for Advanced Analytics, Faculty of Computing and Informatics, Multimedia University, Malaysia.
(2) General Studies Department, Sultan Salahuddin Abdul Aziz Shah Polytechnic, Malaysia.
(3) Division of Neurosurgery, Department of Surgery, Faculty of Medicine, University of Malaya, Malaysia.

Code and results for the manuscript of the same project (not yet peer reviewed).

**Status of the analyses.** The study was not pre-registered. The plan was changed eleven times; every change is written
at the top of the notebook concerned and listed in the paper's supplement (Table S1).

**Companion study.** The STN-GPe circuit and the fit it builds on: https://github.com/tanvir-hasib/pd-stn-circuit-sbi

## Contents

| Folder | What |
|---|---|
| `src/` | model, simulators, statistics and data readers |
| `notebooks/` | the analyses, in order, with their outputs |
| `results/` | the numbers behind the paper (tables and JSON) |
| `figures/` | figures made by the notebooks; `figures/paper/` holds the figures of the paper |
| `paper_figures/` | code of the paper's figures |
| `data/` | structural connectome of the ENIGMA Toolbox, with its licence; STN and MEG measures of ds004998 from the companion repository |

| Notebooks | Step |
|---|---|
| 01-10b | earlier stage: model checks, scalp EEG, what EEG can recover (supplement, section S2) |
| 11 | data audit |
| 12, 12b | basal ganglia-thalamo-cortical loop, checks |
| 13, 13b, 13c | fit to STN recordings and size of the levodopa effect |
| 14, 15 | STN-cortex coherence and strength of the route to the cortex |
| 16, 16b | can the effect reach scalp EEG? **16b is the corrected run and replaces 16** |
| 17, 17b | planning of a scalp EEG test in the Oxford data; the test was not run |
| 18 | route ceiling at the motor cortex, and the London cohort |
| 19 | Berlin cohort and the three cohorts together |
| 20 | do STN and cortical beta change together? |
| 21, 22 | stronger routes, other model constants, and checks of the scalp result; **added after all patient results were known** |

## Data

No recordings are stored here. Download them from their owners and set the folder at the top of each notebook.

| Data set | Source |
|---|---|
| Duesseldorf, STN-LFP and MEG | OpenNeuro ds004998 |
| London, STN-LFP and MEG | https://doi.org/10.6084/m9.figshare.31254136 |
| Berlin, spectra | Source Data file of Binns et al. (2025) |
| New Mexico and San Diego, EEG | OpenNeuro ds003490 and ds002778 |
| Iowa, EEG (earlier stage only) | OpenNeuro ds004584 |
| Oxford, STN-LFP and EEG (planning only) | https://doi.org/10.5287/bodleian:mzJ7YwXvo, under its own terms |

Notebook 17b also needs `oxford_stn_statistics.csv`, made by the companion repository from the Oxford files. Per-patient
values and patient codes from Oxford are not shared here, so two outputs of notebook 11 were removed.

## Running

1. `pip install -r requirements.txt`. The versions used are in `versions.txt`. Install PyTorch for your GPU from pytorch.org.
2. Run the notebooks in order. Simulation banks, caches and trained networks (several hundred MB) are not stored here;
   the notebooks rebuild them. A GPU is strongly advised.

## Figures of the paper

    cd paper_figures
    python make_figures.py          # Figures 1-7 and S1-S5, into figures/paper/
    python make_figures.py 2 5 S1   # only some of them

Every number is read from `results/` or computed from the source tables. Figures 6 and 7 need the Berlin Source Data
file (`41467_2025_58825_MOESM4_ESM.zip`); it is searched in the usual folders, or give it with `--berlin "path"`.
Figure 1 needs the fsaverage template, which MNE downloads the first time. The example in Figure 1c,d is an illustration
and enters no test; `simulate_fig1_example.py` makes it (a few minutes on a CPU), and its output is stored.

## Licence

Code: MIT (see `LICENSE`). `data/`: BSD 3-Clause, ENIGMA Toolbox (see `data/ENIGMA_LICENSE.txt`).
