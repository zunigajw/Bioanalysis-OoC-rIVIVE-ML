# Bioanalysis-OoC-rIVIVE-ML

Database Curation: one command builds a database of physicochemical, ADME and protein-binding data for the
compounds in `Project_Files/compound_list.csv`, plus one spreadsheet per data source.
From the database it then makes the train and eval tensors for a model, and `just check` checks them.

```
git clone https://github.com/zunigajw/Bioanalysis-OoC-rIVIVE-ML && cd Bioanalysis-OoC-rIVIVE-ML && just
just check
```

Requires `git`, `podman` and `just` (see the course setup). Everything else runs inside the container.

## Pipeline flow

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460, "nodeSpacing": 30, "rankSpacing": 45, "padding": 18}}}%%
flowchart TD
    J["<b>justfile</b> (Database Curation)<br/>the one command: just"]
    C["<b>Containerfile</b> (Podman)<br/>builds the same Linux environment on any computer:<br/>Python 3.12, RDKit, pandas, pinned versions"]
    G["<b>GenDB</b> (makefile)<br/>runs every step in order"]
    S["<b>Data_Pipeline.sql</b><br/>creates the empty database tables"]
    P[/"<b>Project_Files/compound_list.csv</b><br/>128 compounds: name + SMILES"/]

    R["<b>rdkit_features.py</b> (RDKit)<br/>canonical SMILES and InChIKey<br/>217 descriptors: MolWt, LogP, TPSA,<br/>H-bond donors/acceptors ...<br/>Morgan fingerprints: radius 2, 2048 bits"]
    M["<b>chembl.py</b> (ChEMBL 37)<br/>mechanism-of-action targets<br/>human ADME, split in vivo / in vitro / unspecified:<br/>Absorption: F, Fa, Papp, Tmax, Cmax, AUC<br/>Distribution: Fu, PPB, Vdss, Vd<br/>Metabolism: CL, CLH, T1/2, MRT, stability, Km, Vmax<br/>Excretion: CL_renal, drug excretion<br/>study details: dosed drug, health status, gender,<br/>N, age, dose, route, formulation<br/>binding affinities (pChEMBL)"]
    I["<b>ice.py</b> (NICEATM ICE)<br/>plasma fraction unbound:<br/>httk human and rat (measured),<br/>OPERA human (predicted)"]

    XR[/"<b>rdkit.xlsx</b><br/>database tables: compounds,<br/>rdkit_descriptors, morgan_fingerprints"/]
    XM[/"<b>chembl.xlsx</b><br/>database tables: chembl_molecules,<br/>chembl_mechanisms, chembl_adme, chembl_binding"/]
    XI[/"<b>ice.xlsx</b><br/>database table: ice_fraction_unbound"/]
    D[/"<b>ooc_drug_ml.db</b><br/>one SQLite file holding all of the tables above,<br/>linked by compound_id"/]

    T["<b>tensors.py</b><br/>x: 217 descriptors + 2048 Morgan bits per compound<br/>y: every ADME parameter, one unit per column,<br/>protein binding as fraction unbound (fu = 1 - PPB / 100)<br/>groups: Bemis-Murcko scaffold, merged by InChIKey skeleton<br/>whole groups to train or eval (20 %, seed 42)<br/>train groups in 5 cross-validation folds"]
    TT[/"<b>train.safetensors</b> + <b>eval.safetensors</b><br/>x, y, y_mask, compound_id, group, fold"/]
    XT[/"<b>tensors.xlsx</b><br/>split per compound, targets and unit conversions,<br/>values left out and why"/]
    K["<b>check.py</b> (just check)<br/>no compound, scaffold group or molecule in both sets<br/>folds, fractions 0-1, train-only fill values,<br/>same bytes on rebuild, TensorDataset + DataLoader<br/>each with a negative control that must fail"]
    XK[/"<b>check.xlsx</b><br/>PASS / FAIL per check and its negative control"/]

    J --> C --> G --> S --> P
    P --> R & M & I
    R --> XR
    M --> XM
    I --> XI
    XR & XM & XI --> D
    D --> T --> TT & XT
    TT --> K --> XK
```

Rectangles are code; slanted boxes are data files (the input list and every output).

## What `just` creates in `output/` (not stored in the repository)

| File | What is in it |
|---|---|
| `ooc_drug_ml.db` | The database. Tables: `compounds`, `rdkit_descriptors`, `morgan_fingerprints`, `chembl_molecules`, `chembl_mechanisms`, `chembl_adme`, `chembl_binding`, `ice_fraction_unbound`, `sources`; columns are described in `Data_Pipeline.sql` |
| `rdkit.xlsx` | Compounds (SMILES, InChIKey), the 217 RDKit descriptors, Morgan fingerprint bits |
| `chembl.xlsx` | ChEMBL match per compound; ADME summaries (in vivo, in vitro, unspecified); one sheet per ADME parameter and system with every human value, its units, reported error and study details; mechanism targets; binding |
| `ice.xlsx` | Plasma fraction unbound per compound (httk human and rat, OPERA predicted with applicability domain) |
| `train.safetensors` | Training compounds: tensors listed below |
| `eval.safetensors` | Evaluation compounds; never used for fitting or for fill values |
| `tensors.xlsx` | Split: train or eval, fold and scaffold group per compound, with every target value; Targets: each y column, its source, the units as reported and the conversion, compounds in train and eval; Left out: values not used and why; Source: settings |
| `check.xlsx` | Written by `just check`: each check, PASS or FAIL, and its negative control |

## Train and eval tensors

| Tensor | Shape, type | What it is |
|---|---|---|
| `x` | compounds x 2265, float32 | 217 RDKit descriptors (alphabetical), then Morgan bits 0-2047 |
| `y` | compounds x 58, float32 | Every ADME parameter, one column per parameter, system and unit (names in the metadata and in `tensors.xlsx`); NaN = no value |
| `y_mask` | compounds x 58, bool | True where `y` has a value |
| `compound_id` | compounds, int64 | Links back to the database |
| `group` | compounds, int64 | Scaffold group |
| `fold` | compounds, int64 | Cross-validation fold 0-4 (train); -1 in eval |
| `x_median` | 217, float32 (train only) | Train medians used to fill missing descriptor values in both files |

How the targets are made:

- **Protein binding on one scale, the fraction unbound in plasma (fu):** ICE fu (httk human and rat, OPERA human
  predicted) and ChEMBL Fu as reported (all 0-1); ChEMBL PPB (% bound) as fu = 1 - PPB / 100. F and Fa are fractions too.
- **One unit per column:** every other ChEMBL unit is converted with the factors in `UNITS` in `tensors.py`
  (for example L/hr to mL/min x 16.67, nm/s to 10^-6 cm/s x 0.1, Cmax ug/mL to nM with the molecular weight).
  Units that would need a body weight (mL/min against mL/min/kg) stay in separate columns.
- **Exact values only:** relation `=` or none given; censored values (<, >, ~) and units with an unclear meaning are
  left out and counted in `tensors.xlsx`. A compound with several values in one column gets their median.

How the split avoids leakage:

- **Groups, not rows:** each compound gets the Bemis-Murcko scaffold of its largest fragment, without stereochemistry;
  scaffolds that share an InChIKey skeleton are merged, so duplicates, salts and stereoisomers stay together. Whole
  groups go to train or eval (128 compounds, 85 groups: train 102, eval 26).
- **Folds inside train, also by group:** train groups are dealt, largest first, into 5 folds of 20-21 compounds.
- **Fill values from train only:** a descriptor RDKit could not compute is filled with the train median. No other
  scaling is done here, so a model fits its own scaling inside each fold.
- **Deterministic:** every query has `ORDER BY`; the group order comes from SHA-256 of `"42:<scaffold>"`; the
  metadata is one sorted JSON key, because safetensors writes several keys in a random order. The same database
  gives byte-identical files, which `just check` tests by rebuilding them.

Loading:

```python
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, TensorDataset

train = load_file("output/train.safetensors")
test = load_file("output/eval.safetensors")

k = 0                                    # cross-validation: fold k is validation, the rest is fit
fit, val = train["fold"] != k, train["fold"] == k
loader = DataLoader(TensorDataset(train["x"][fit], train["y"][fit], train["y_mask"][fit]),
                    batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(42))
```
