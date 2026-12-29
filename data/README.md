# data/

| File | What | Source |
|---|---|---|
| `hcp_strucMatrix_ctx.csv` | HCP structural connectome, 68 Desikan–Killiany cortical regions (ENIGMA order) | ENIGMA Toolbox, `enigmatoolbox/datasets/matrices/hcp_connectivity/strucMatrix_ctx.csv`, commit 4f4ff06 |
| `hcp_strucLabels_ctx.csv` | Region names for that matrix (`L_bankssts`, ...) | same folder, `strucLabels_ctx.csv` |
| `ENIGMA_LICENSE.txt` | BSD-3 licence of the ENIGMA Toolbox | ENIGMA repository |
| `ds004998_statistics.csv` | STN and MEG measures per recording of OpenNeuro ds004998 (Rassoulou et al., 2024) | companion repository `pd-stn-circuit-sbi`, `results/`; the same table is unpacked by notebook 13 |

`src/nmm_v51.load_hcp_dk68` reorders the matrix by name to the project's region order (lh then rh, alphabetical).
Cite: Larivière S. et al. (2021) The ENIGMA Toolbox: multiscale neural contextualization of multisite neuroimaging datasets. *Nature Methods* 18, 698–700.
