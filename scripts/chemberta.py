"""ChemBERTa embedding of every compound: the learned representation the RDKit descriptor blocks cannot give.

Why this stage exists. The descriptor blocks of chemometrics.py hold no ionization state: RDKit has no pKa and no
logD at pH 7.4, and Gasteiger partial-charge extremes are not a charge class. Toma (Pharm. Res. 2019) shows that
the ionization state at blood pH changes a large block of descriptors (the correlation between MLOGP on neutral and
on ionized SMILES is below 0.70 on their training set), and Yuan (Chemom. Intell. Lab. Syst. 2020) finds
ionization- and polarizability-related descriptors second only to lipophilicity for plasma protein binding. A
pretrained SMILES transformer reads the string itself - charges, counter-ions, aromatic systems and substitution
pattern as written - so it carries information no 2D descriptor in the table encodes.

Model: seyonec/ChemBERTa-zinc-base-v1 with its matching AutoTokenizer, as in Pradhan (ChemRxiv 2026), where
ChemBERTa and ChemBERTa + graph-network fusions beat Random Forest and XGBoost on circular fingerprints for plasma
protein binding under a Bemis-Murcko scaffold split. The embedding of a compound is the last hidden state
mean-pooled over its non-padding tokens (the fusion pooling of that paper, not the [CLS] vector), 768 numbers,
SMILES truncated or padded to 128 tokens. Nothing here is fitted on any endpoint: the weights are frozen and the
same embedding serves retention, fraction unbound and the cluster design, so this stage cannot leak a target.

The embedding is written whole; the components that the cluster design and the models read are a PCA of it fitted
on the embeddings alone (unsupervised, like every other reduction in this project), keeping PCA_VARIANCE of the
variance up to PCA_MAX components. Standardisation for modelling is left to the stage that fits a model, which
scales on its own training rows only (Pradhan's z-score on the training set).

Offline runs: set CHEMBERTA_OFFLINE=1 to use only the local Hugging Face cache and never reach the network.

Input : output/ooc_drug_ml.db (compounds: the SMILES of every compound that parsed)
Output: output/chemberta.safetensors (compound_id, embedding, components, explained variance) and
        output/chemberta.xlsx
Usage : python scripts/chemberta.py <database.db>
"""
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.numpy import save_file, load_file

MODEL = "seyonec/ChemBERTa-zinc-base-v1"
MAX_TOKENS = 128            # Pradhan (2026): SMILES truncated or padded to 128
BATCH = 64
PCA_VARIANCE = 0.95         # components kept for the design and the models
PCA_MAX = 32
OFFLINE = os.environ.get("CHEMBERTA_OFFLINE") == "1"

db = Path(sys.argv[1])
out = db.parent
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ---- the SMILES of every compound that parsed ------------------------------------------------------------------------
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
columns = [r[1] for r in con.execute("PRAGMA table_info(compounds)")]
smiles_column = next((c for c in ("smiles", "canonical_smiles", "smiles_canonical", "structure") if c in columns), None)
if smiles_column is None:
    sys.exit(f"compounds has no SMILES column (columns: {', '.join(columns)})")
compounds = pd.read_sql(f"SELECT compound_id, name, {smiles_column} AS smiles FROM compounds "
                        "WHERE parse_ok = 1 ORDER BY compound_id", con)
con.close()
compounds = compounds[compounds.smiles.notna() & (compounds.smiles.str.len() > 0)].reset_index(drop=True)
if compounds.empty:
    sys.exit("no compound with a SMILES string: nothing to embed")

# ---- the model -------------------------------------------------------------------------------------------------------
from transformers import AutoModel, AutoTokenizer      # noqa: E402  (imported here so the message above comes first)

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=OFFLINE)
    model = AutoModel.from_pretrained(MODEL, local_files_only=OFFLINE)
except Exception as e:                                  # no weights and no network: say so plainly, change nothing
    sys.exit(f"chemberta: {MODEL} could not be loaded ({type(e).__name__}: {e}). "
             "With CHEMBERTA_OFFLINE=1 only the local Hugging Face cache is read; unset it to download the weights.")
model.eval()
hidden = int(model.config.hidden_size)

started, embedding = time.time(), np.zeros((len(compounds), hidden), dtype=np.float32)
truncated = 0
with torch.no_grad():
    for start in range(0, len(compounds), BATCH):
        batch = compounds.smiles.iloc[start:start + BATCH].tolist()
        tokens = tokenizer(batch, padding="max_length", truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        truncated += int(sum(len(tokenizer(s, truncation=False)["input_ids"]) > MAX_TOKENS for s in batch))
        state = model(**tokens).last_hidden_state                       # (batch, tokens, hidden)
        mask = tokens["attention_mask"].unsqueeze(-1).to(state.dtype)   # mean over the real tokens only
        pooled = (state * mask).sum(1) / mask.sum(1).clamp(min=1)
        embedding[start:start + len(batch)] = pooled.numpy().astype(np.float32)
        if start % (BATCH * 20) == 0:
            print(f"  {start + len(batch)}/{len(compounds)} compounds embedded", flush=True)
elapsed = time.time() - started

# ---- unsupervised reduction of the embedding -------------------------------------------------------------------------
centre = embedding.mean(0)
centred = embedding - centre
_, singular, right = np.linalg.svd(centred, full_matrices=False)
variance = singular ** 2 / max(1, len(centred) - 1)
share = variance / variance.sum()
n_components = int(min(PCA_MAX, max(2, np.searchsorted(np.cumsum(share), PCA_VARIANCE) + 1)))
components = (centred @ right[:n_components].T).astype(np.float32)

meta = {"model": MODEL, "pooling": "mean over non-padding tokens of the last hidden state",
        "max_tokens": MAX_TOKENS, "hidden_size": hidden, "compounds": int(len(compounds)),
        "smiles_column": smiles_column, "truncated_smiles": int(truncated), "offline": OFFLINE,
        "n_components": n_components, "variance_kept": float(np.cumsum(share)[:n_components][-1]),
        "pca_variance_target": PCA_VARIANCE, "component_variance_share": [float(v) for v in share[:n_components]],
        "fitted_on": "the embeddings alone; no endpoint is read in this stage"}
tensors = {"compound_id": compounds.compound_id.to_numpy(np.int64),
           "embedding": embedding, "components": components,
           "component_variance_share": share[:n_components].astype(np.float32),
           "embedding_mean": centre.astype(np.float32)}
save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, out / "chemberta.safetensors",
          metadata={"info": json.dumps(meta, sort_keys=True)})
back = load_file(out / "chemberta.safetensors")     # safetensors can scramble non-contiguous arrays: read it back
if not np.allclose(back["embedding"], embedding) or not np.allclose(back["components"], components):
    sys.exit("chemberta.safetensors does not read back as written: the array layout was scrambled")

summary = pd.DataFrame(
    [["Model", MODEL], ["Tokenizer", f"AutoTokenizer of {MODEL}"],
     ["Pooling", "mean of the last hidden state over the non-padding tokens"],
     ["SMILES length", f"padded or truncated to {MAX_TOKENS} tokens ({truncated} compounds truncated)"],
     ["Compounds", f"{len(compounds)} (column {smiles_column} of compounds, parse_ok = 1)"],
     ["Embedding", f"{hidden} numbers per compound"],
     ["Components kept", f"{n_components} (PCA of the embeddings alone, "
                         f"{np.cumsum(share)[n_components - 1]:.1%} of the variance)"],
     ["Endpoint read", "none: the weights are frozen and no target is used, so the embedding cannot leak one"],
     ["Time", f"{elapsed / 60:.1f} min on {torch.get_num_threads()} threads"]],
    columns=["Item", "Value"])
with pd.ExcelWriter(out / "chemberta.xlsx") as xl:
    summary.to_excel(xl, sheet_name="Source", index=False)
    compounds.assign(**{f"component {i + 1}": components[:, i] for i in range(min(8, n_components))}) \
        .to_excel(xl, sheet_name="Compounds", index=False)
    pd.DataFrame({"component": np.arange(1, n_components + 1), "variance share": share[:n_components],
                  "cumulative": np.cumsum(share[:n_components])}).to_excel(xl, sheet_name="Components", index=False)
print(f"chemberta: {len(compounds)} compounds embedded with {MODEL} ({hidden} numbers each, {truncated} SMILES "
      f"truncated at {MAX_TOKENS} tokens) in {elapsed / 60:.1f} min; {n_components} PCA components kept "
      f"({np.cumsum(share)[n_components - 1]:.1%} of the variance) -> chemberta.safetensors, chemberta.xlsx")
