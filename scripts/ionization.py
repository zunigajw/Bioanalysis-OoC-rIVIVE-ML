"""Ionization state at blood pH: the charge, the logD(7.4) and the acid and base groups the neutral descriptors miss.

Why this stage exists. Plasma protein binding is in large part an electrostatic problem. Acidic drugs bind human serum
albumin at its warfarin and diazepam sites, basic drugs prefer alpha-1-acid glycoprotein, and the two behave
differently enough that Kratochwil (Biochem. Pharmacol. 2002) treats them as separate problems. None of that reaches
a model built on the RDKit table: RDKit has no pKa and no distribution coefficient, so every descriptor in
rdkit_descriptors describes the neutral molecule drawn in the SMILES string. Toma (Pharm. Res. 2019) measures the
cost directly - MLOGP computed on neutral and on ionized SMILES correlates below 0.70 - and Yuan (Chemom. Intell.
Lab. Syst. 2020) ranks ionization second only to lipophilicity for this endpoint. This stage supplies what is
missing: the fractional charge at pH 7.4, logD(7.4), the acid and base group counts, and the RDKit descriptors
recomputed on the species that actually exists in blood.

Why not the obvious sources. The ChemAxon fields (cx_most_apka, cx_most_bpka, cx_logd, molecular_species) are not
used and are in any case no longer served by the public ChEMBL release: a query for them returns null for every
molecule. Dimorphite-DL is installed, and its SMARTS site table is the basis of the table below, but its own
protonation call is not used, because its two fall-through groups sit within half a unit of blood pH - generic
Phenol has a mean of 7.07 and generic amine 8.16 - and so a yes-or-no protonation decision made at that mean is a
coin toss exactly where it matters. Paracetamol (pKa 9.46) comes back from it as the phenolate.

What is done instead. Each site matched by the table below is given a fractional occupancy from the
Henderson-Hasselbalch equation at pH 7.4, so a site whose pKa is near blood pH contributes a fraction of a charge
rather than a whole one, and the standard deviation of its class travels with it as an uncertainty feature. The
table is ordered specific before generic: the first pattern to claim a heavy atom owns it, which is how a phenol
keeps its own pKa instead of falling through to an average over the nitrophenols. Two sites of the same sign that
sit within SECOND_IONIZATION_REACH bonds of each other are corrected for the second ionization being the harder one
(piperazine 9.8 and 5.6, ethylenediamine 9.9 and 7.1), without which every diamine comes out doubly charged.

logD(7.4) follows from the neutral partition coefficient and the fraction of the molecule that is still neutral,
logD = logP + log10(f_neutral), the standard relation when only the neutral species partitions. On the reference
panel this reproduces ibuprofen near 1.0, propranolol near 1.4 and paracetamol near 0.5.

Known limitation, stated rather than hidden: ring substituents do not shift the pKa of the group they sit on, so an
activated phenol (a nitrophenol, pKa near 7.2) is treated as a plain phenol at 9.9 and comes out too neutral. The
panel below reports the error on every class it covers, and PANEL_MIN_CORRECT is enforced: if the table stops
reproducing known chemistry this stage fails rather than writing features.

Input : output/ooc_drug_ml.db (compounds: the SMILES of every compound that parsed)
Output: output/ionization.safetensors (compound_id, features, feature names) and output/ionization.xlsx
Usage : python scripts/ionization.py <database.db>
"""
import json
import math
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, MACCSkeys, rdMolDescriptors
from safetensors.numpy import load_file, save_file

RDLogger.DisableLog("rdApp.*")

PH = 7.4                        # blood: the pH the binding endpoint happens at
# The mobile phase of every reversed-phase method in this study is 0.1% formic acid in water and methanol, whose
# apparent pH is about 2.7. Retention happens there, not in blood, and the difference is not a detail: at pH 2.7
# every carboxylic acid is protonated and neutral, so an acid that is an anion in plasma is uncharged on the
# column and retains far more strongly, while a basic amine is fully cationic and retains far less. Using logD 7.4
# for retention would therefore have the sign of the ionization correction backwards for every acid in the set.
MOBILE_PH = 2.7
SECOND_IONIZATION_REACH = 4     # bonds: beyond this, two sites of one sign are treated as independent
SECOND_IONIZATION_COST = {2: 2.5, 3: 2.0, 4: 1.5}   # pKa units the weaker of a close pair gives up
DOMINANT = 0.5                  # a site is drawn charged in the modelled species above this occupancy
NO_ACID, NO_BASE = 14.0, -2.0   # the pKa standing for "this molecule has no acidic / no basic site at all"
ZWITTERION_PENALTY = 3.0        # log units the net-neutral zwitterion partitions below the uncharged form
MACCS_BITS = 167                # the MACCS key set; key 0 is unused by definition and drops out on prevalence
MACCS_PREVALENCE = 0.02         # a key present in fewer, or in all but fewer, than this share of compounds is noise
PANEL_MIN_CORRECT = 0.80        # the share of the reference panel the table must place in the right class
WORKERS = max(1, int(os.environ.get("IONIZATION_WORKERS") or os.cpu_count() or 1))

# ---- the site table: (name, acid or base, SMARTS whose FIRST atom is the ionizing heavy atom, pKa, sd) --------------
# Ordered specific before generic. pKa values are aqueous, 25 C, from the compilations cited in the comments; the
# standard deviation is the spread of the class those values come from, and is carried through as uncertainty.
SITES = (
    # --- acids: the site loses a proton and the atom takes a negative charge ---
    ("Sulfonic acid", "acid", "[OX2H1]-[SX4](=[OX1])(=[OX1])-[#6]", -1.0, 1.0),           # fully ionized at any pH
    ("Phosphate or phosphonate", "acid", "[OX2H1]-[PX4]=[OX1]", 2.0, 1.0),
    ("Carboxylic acid", "acid", "[OX2H1]-[CX3](=[OX1])-[#6,#1]", 4.4, 1.0),               # aliphatic 4.8, aryl 4.2
    ("Tetrazole", "acid", "[nX3H1]1[nX2][nX2][nX2][cX3]1", 4.9, 0.5),                     # Ostrovskii: 4.86 - 5.50
    ("Tetrazole", "acid", "[nX3H1]1[nX2][nX2][cX3][nX2]1", 4.9, 0.5),
    ("Acyl sulfonamide", "acid", "[NX3H1](-[SX4](=[OX1])(=[OX1]))-[CX3]=[OX1]", 4.5, 1.0),
    ("Enol of a 1,3-dicarbonyl", "acid", "[OX2H1]-[CX3]=[CX3]-[CX3]=[OX1]", 5.5, 1.0),
    # The vinylogous acid of the coumarin anticoagulants, and of the hydroxy-pyridones and hydroxy-chromones that
    # share its arrangement. RDKit reads the lactone carbonyl of a 4-hydroxycoumarin as an aromatic carbon with an
    # exocyclic oxygen, so the aliphatic enol pattern above cannot reach it and warfarin would fall through to
    # Phenol at 9.9 and come out neutral - wrong for the ligand that defines albumin's site I. From
    # 4-hydroxycoumarin 4.6, phenprocoumon 4.2, acenocoumarol 4.7 and warfarin 5.1.
    ("Vinylogous acid, 4-hydroxycoumarin type", "acid", "[OX2H1]-c:c:c=[OX1]", 4.8, 0.6),
    ("Heteroaryl sulfonamide", "acid", "[NX3H1](-[SX4](=[OX1])(=[OX1]))-[c;$(c:n)]", 6.0, 1.0),   # sulfamethoxazole
    ("Thiophenol", "acid", "[SX2H1]-c", 6.6, 1.0),
    ("Imide", "acid", "[NX3H1](-[CX3]=[OX1])-[CX3]=[OX1]", 8.3, 0.8),                     # phenytoin 8.3
    ("Aryl sulfonamide", "acid", "[NX3H1](-[SX4](=[OX1])(=[OX1]))-c", 8.5, 1.2),
    ("Phenol", "acid", "[OX2H1]-c", 9.9, 1.0),                                            # phenol 9.95, cresols 10.2
    ("Primary sulfonamide", "acid", "[NX3H2]-[SX4](=[OX1])(=[OX1])", 10.1, 0.5),          # benzenesulfonamide 9.8
    ("Alkyl sulfonamide", "acid", "[NX3H1](-[SX4](=[OX1])(=[OX1]))-[CX4]", 10.5, 1.0),
    ("Alkyl thiol", "acid", "[SX2H1]-[CX4]", 10.5, 0.5),                                  # ethanethiol 10.50
    # --- bases: the site gains a proton and the atom takes a positive charge ---
    ("Guanidine", "base", "[NX2]=[CX3](-[NX3])-[NX3]", 12.5, 1.0),
    ("Amidine", "base", "[NX2]=[CX3](-[NX3])-[#6]", 11.5, 1.0),                           # benzamidine 11.6
    ("Secondary alkylamine", "base",
     "[NX3;H1;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c);!$(N-C#N);"
     "!$(N-[CX4]-[!#6;!#1]);!$(N-[CX4]-[CX4]-[!#6;!#1]);!$(N-[CX4]-c);!$(N-[CX4]-[#6]=[#6])]-[CX4]", 10.9, 0.5),
    ("Primary alkylamine", "base",
     "[NX3;H2;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c);!$(N-C#N);"
     "!$(N-[CX4]-[!#6;!#1]);!$(N-[CX4]-[CX4]-[!#6;!#1]);!$(N-[CX4]-c);!$(N-[CX4]-[#6]=[#6])]-[CX4]", 10.6, 0.4),
    ("Tertiary alkylamine", "base",
     "[NX3;H0;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c);!$(N-C#N);"
     "!$(N-[CX4]-[!#6;!#1]);!$(N-[CX4]-[CX4]-[!#6;!#1]);!$(N-[CX4]-c);!$(N-[CX4]-[#6]=[#6])]-[CX4]", 10.0, 0.6),
    ("Beta-hydroxy amine", "base",
     "[NX3;H1,H2;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c);!$(N-C#N)]-[CX4]-[CX4]-[OX2H1]", 9.5, 0.3),
    ("Benzylic amine", "base",
     "[NX3;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c);!$(N-C#N)]-[CX4]-c", 9.4, 0.4),
    ("Deactivated amine", "base",
     "[NX3;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c);!$(N-C#N)]-[CX4]", 8.0, 1.5),   # morpholine 8.4
    ("Imidazole", "base", "[nX2]1[cX3][nX3H1][cX3][cX3]1", 6.9, 0.8),
    ("Pyridine", "base", "[nX2;$(n1ccccc1),$(n1ccncc1),$(n1cnccc1)]", 5.2, 1.0),
    # An aniline on an electron-poor ring is a far weaker base than aniline itself, and drug anilines nearly always
    # are: the sulfa drugs, the loop diuretics and the anthranilic acids all carry a sulfonyl, a carboxyl, a nitro
    # or a nitrile on the same ring. At blood pH this changes nothing, since both forms are neutral there, but in
    # the mobile phase at pH 2.7 the generic value of 4.6 made furosemide and sulfamethoxazole cations when their
    # measured pKa values are below 2. Ortho, meta and para are all matched.
    ("Deactivated aniline", "base",
     "[NX3;H1,H2;!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-C#N)]-[c;"
     "$(c:c-[$([SX4](=[OX1])=[OX1]),$([CX3](=[OX1])-[OX2H1,OX1-]),$([NX3+](=[OX1])[OX1-]),$(C#N)]),"
     "$(c:c:c-[$([SX4](=[OX1])=[OX1]),$([CX3](=[OX1])-[OX2H1,OX1-]),$([NX3+](=[OX1])[OX1-]),$(C#N)]),"
     "$(c:c:c:c-[$([SX4](=[OX1])=[OX1]),$([CX3](=[OX1])-[OX2H1,OX1-]),$([NX3+](=[OX1])[OX1-]),$(C#N)])]",
     1.8, 0.8),
    ("Aniline", "base", "[NX3;H1,H2;!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-C#N)]-c", 4.6, 1.0),
)

# ---- group counts: exact substructure counts, the functional groups that drive binding ------------------------------
# These do not depend on any pKa estimate, so they are the part of this stage that cannot be wrong about chemistry.
GROUPS = (
    ("Carboxylic acid groups", "[CX3](=[OX1])-[OX2H1]"),
    ("Carboxylate groups", "[CX3](=[OX1])-[OX1-]"),
    ("Sulfonamide groups", "[SX4](=[OX1])(=[OX1])-[NX3]"),
    ("Sulfonic acid groups", "[SX4](=[OX1])(=[OX1])-[OX2H1,OX1-]"),
    ("Phosphorus acid groups", "[PX4](=[OX1])-[OX2H1,OX1-]"),
    ("Tetrazole rings", "[nX3H1,nX2-]1[nX2][nX2][nX2,cX3][cX3,nX2]1"),
    ("Phenol groups", "[OX2H1]-c"),
    ("Imide groups", "[NX3H1](-[CX3]=[OX1])-[CX3]=[OX1]"),
    ("Primary aliphatic amines", "[NX3;H2;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c)]-[CX4]"),
    ("Secondary aliphatic amines", "[NX3;H1;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c)]-[CX4]"),
    ("Tertiary aliphatic amines", "[NX3;H0;!$(N-[!#6]);!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-c)]-[CX4]"),
    ("Aniline nitrogens", "[NX3;!$(N-C=[O,S,N]);!$(N-S(=O)=O)]-c"),
    ("Pyridine-type nitrogens", "[nX2]"),
    ("Amide groups", "[NX3]-[CX3]=[OX1]"),
    ("Ester groups", "[#6]-[CX3](=[OX1])-[OX2]-[#6]"),
    ("Quaternary nitrogens", "[NX4+]"),
    ("Nitro groups", "[$([NX3](=[OX1])=[OX1]),$([NX3+](=[OX1])[OX1-])]"),
    ("Nitrile groups", "[NX1]#[CX2]"),
    ("Halogens", "[F,Cl,Br,I]"),
    # Named for what the pattern matches rather than "Aromatic rings", which is already the readable name of
    # RDKit's NumAromaticRings; clusters.py requires every column to carry a distinct one.
    ("Aromatic six-membered rings", "[a;R]1[a;R][a;R][a;R][a;R][a;R]1"),
)

# ---- the reference panel: drugs whose class at pH 7.4 is not in doubt ----------------------------------------------
PANEL = (
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "anion"),
    ("naproxen", "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "anion"),
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", "anion"),
    ("indomethacin", "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1", "anion"),
    ("warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", "anion"),
    ("furosemide", "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", "anion"),
    ("sulfamethoxazole", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1", "anion"),
    ("probenecid", "CCCN(CCC)S(=O)(=O)c1ccc(C(=O)O)cc1", "anion"),
    ("propranolol", "CC(C)NCC(O)COc1cccc2ccccc12", "cation"),
    ("atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "cation"),
    ("metoprolol", "COCCc1ccc(OCC(O)CNC(C)C)cc1", "cation"),
    ("diphenhydramine", "CN(C)CCOC(c1ccccc1)c1ccccc1", "cation"),
    ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C", "cation"),
    ("verapamil", "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC", "cation"),
    ("amphetamine", "CC(N)Cc1ccccc1", "cation"),
    ("paracetamol", "CC(=O)Nc1ccc(O)cc1", "neutral"),
    ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "neutral"),
    ("carbamazepine", "NC(=O)N1c2ccccc2C=Cc2ccccc21", "neutral"),
    ("diazepam", "CN1c2ccc(Cl)cc2C(=Nc2ccccc2)CC1=O", "neutral"),
    ("phenytoin", "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1", "neutral"),
    ("gabapentin", "NCC1(CC(=O)O)CCCCC1", "zwitterion"),
    ("levofloxacin", "CC1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23", "zwitterion"),
)

PATTERNS = [(name, kind, Chem.MolFromSmarts(sma), pka, sd) for name, kind, sma, pka, sd in SITES]
if any(p is None for _, _, p, _, _ in PATTERNS):
    sys.exit("ionization: a site SMARTS does not compile: " +
             ", ".join(n for (n, _, p, _, _) in PATTERNS if p is None))
GROUP_PATTERNS = [(name, Chem.MolFromSmarts(sma)) for name, sma in GROUPS]
if any(p is None for _, p in GROUP_PATTERNS):
    sys.exit("ionization: a group SMARTS does not compile: " + ", ".join(n for n, p in GROUP_PATTERNS if p is None))

DESCRIPTORS = (("Lipophilicity", Crippen.MolLogP), ("Molar refractivity", Crippen.MolMR),
               ("Polar surface area", rdMolDescriptors.CalcTPSA), ("Labute surface area", rdMolDescriptors.CalcLabuteASA),
               ("Hydrogen bond donors", rdMolDescriptors.CalcNumHBD), ("Hydrogen bond acceptors",
                                                                       rdMolDescriptors.CalcNumHBA))
FEATURES = (["Net charge", "Anionic charge", "Cationic charge", "Acid sites", "Base sites",
             "Sites near blood pH", "Charge uncertainty", "Neutral fraction", "logD 7.4",
             "Strongest acid pKa", "Strongest base pKa", "Is anion", "Is cation", "Is zwitterion", "Is neutral",
             # The same quantities at the mobile-phase pH, for retention. Named for the phase rather than for the
             # number so the names do not change if MOBILE_PH is retuned; the pH itself is in the metadata.
             "Mobile phase net charge", "Mobile phase anionic charge", "Mobile phase cationic charge",
             "Mobile phase neutral fraction", "Mobile phase logD"]
            + [f"{n}, ionized" for n, _ in DESCRIPTORS]
            + ["Lipophilicity shift on ionization"]
            + [n for n, _ in GROUPS]
            # The share of heavy atoms that are aromatic: a continuous measure of the pi system a biphenyl phase
            # stacks against, where the ring counts are structural modifiers. Zero for a molecule without a ring.
            + ["Aromatic atom fraction"])
CLASSES = ("neutral", "anion", "cation", "zwitterion")


def sites_of(mol):
    """Every ionizable site of one molecule, specific patterns claiming their atoms before the generic ones.

    Returns a list of (atom index, 'acid' or 'base', pKa, sd, class name) with the second-ionization correction
    already applied: of two sites of one sign within SECOND_IONIZATION_REACH bonds, the weaker one gives up pKa,
    which is what keeps a diamine from coming out doubly charged.
    """
    claimed, found = set(), []
    for name, kind, pattern, pka, sd in PATTERNS:
        for match in mol.GetSubstructMatches(pattern, uniquify=True):
            atom = match[0]                     # by construction the first atom of the pattern is the ionizing atom
            if atom not in claimed:
                claimed.add(atom)
                found.append([atom, kind, pka, sd, name])
    if len(found) > 1:
        distance = Chem.GetDistanceMatrix(mol)
        for kind in ("acid", "base"):
            same = [s for s in found if s[1] == kind]
            # The stronger site of a close pair keeps its value; the weaker one is the harder second ionization.
            order = sorted(same, key=lambda s: s[2], reverse=(kind == "base"))
            for i, site in enumerate(order):
                cost = [SECOND_IONIZATION_COST[int(d)]
                        for other in order[:i]
                        for d in (distance[site[0]][other[0]],) if 2 <= d <= SECOND_IONIZATION_REACH]
                if cost:
                    site[2] += -max(cost) if kind == "base" else max(cost)
    return found


def occupancy(kind, pka, ph=PH):
    """Henderson-Hasselbalch: the fraction of the molecule in which this site carries its charge, at this pH."""
    exponent = (pka - ph) if kind == "acid" else (ph - pka)
    return 1.0 / (1.0 + 10.0 ** min(30.0, max(-30.0, exponent)))


def state_at(ph, acids, bases, neutral_logp):
    """Charge and logD at one pH: the same arithmetic as at blood pH, applied where the chemistry happens."""
    anionic = sum(occupancy("acid", s[2], ph) for s in acids)
    cationic = sum(occupancy("base", s[2], ph) for s in bases)
    neutral = (math.prod(1.0 - occupancy("acid", s[2], ph) for s in acids)
               * math.prod(1.0 - occupancy("base", s[2], ph) for s in bases))
    zwitterion = (math.prod(occupancy("acid", s[2], ph) for s in acids)
                  * math.prod(occupancy("base", s[2], ph) for s in bases)) if acids and bases else 0.0
    partitioning = neutral + zwitterion * 10.0 ** -ZWITTERION_PENALTY
    return [cationic - anionic, anionic, cationic, neutral,
            neutral_logp + math.log10(max(partitioning, 1e-12))]


def modelled_species(mol, sites):
    """The molecule as it mostly exists at pH 7.4: every site above DOMINANT occupancy drawn in its charged form."""
    rw = Chem.RWMol(mol)
    for atom_index, kind, pka, _, _ in sites:
        if occupancy(kind, pka) <= DOMINANT:
            continue
        atom = rw.GetAtomWithIdx(atom_index)
        hydrogens = atom.GetTotalNumHs()
        if kind == "acid":
            if hydrogens < 1:
                continue
            atom.SetFormalCharge(atom.GetFormalCharge() - 1)
            atom.SetNumExplicitHs(hydrogens - 1)
        else:
            atom.SetFormalCharge(atom.GetFormalCharge() + 1)
            atom.SetNumExplicitHs(hydrogens + 1)
        atom.SetNoImplicit(True)
    species = rw.GetMol()
    try:
        Chem.SanitizeMol(species)
    except (Chem.KekulizeException, Chem.AtomValenceException, ValueError):
        return mol, False
    return species, True


def row_for(smiles):
    """One compound: the feature row of FEATURES, or None if the SMILES does not parse."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    sites = sites_of(mol)
    acids = [s for s in sites if s[1] == "acid"]
    bases = [s for s in sites if s[1] == "base"]
    anionic = sum(occupancy("acid", s[2]) for s in acids)
    cationic = sum(occupancy("base", s[2]) for s in bases)
    # A site within one standard deviation of blood pH is a site whose charge this table cannot settle.
    near = [s for s in sites if abs(s[2] - PH) < s[3]]
    # logD falls away from logP by the share of the molecule that is charged. A zwitterion is the exception: it is
    # net neutral and does partition, just far worse than the uncharged form, so it is given its own term rather
    # than being written off. Without it gabapentin comes out at -4.8 against a measured -1.1.
    neutral_fraction = math.prod(1.0 - occupancy(s[1], s[2]) for s in sites) if sites else 1.0
    zwitterion_fraction = (math.prod(occupancy("acid", s[2]) for s in acids)
                           * math.prod(occupancy("base", s[2]) for s in bases)) if acids and bases else 0.0
    partitioning = neutral_fraction + zwitterion_fraction * 10.0 ** -ZWITTERION_PENALTY
    species, ok = modelled_species(mol, sites)
    neutral_logp = Crippen.MolLogP(mol)
    is_zwitterion = anionic >= DOMINANT and cationic >= DOMINANT
    row = [anionic * -1 + cationic, anionic, cationic, float(len(acids)), float(len(bases)),
           float(len(near)), float(sum(s[3] for s in near)), neutral_fraction,
           neutral_logp + math.log10(max(partitioning, 1e-12)),
           # No acid site means an infinitely weak acid, and no base site an infinitely weak base. The sentinels say
           # that, rather than leaving a hole for a median to fill with a pKa the molecule does not have.
           min((s[2] for s in acids), default=NO_ACID), max((s[2] for s in bases), default=NO_BASE),
           float(anionic >= DOMINANT and not is_zwitterion), float(cationic >= DOMINANT and not is_zwitterion),
           float(is_zwitterion), float(anionic < DOMINANT and cationic < DOMINANT)]
    row += state_at(MOBILE_PH, acids, bases, neutral_logp)     # the column, not the bloodstream
    row += [float(function(species)) for _, function in DESCRIPTORS]
    row += [float(Crippen.MolLogP(species) - neutral_logp)]
    row += [float(len(species.GetSubstructMatches(pattern, uniquify=True))) for _, pattern in GROUP_PATTERNS]
    heavy = mol.GetNumHeavyAtoms()
    row += [float(sum(a.GetIsAromatic() for a in mol.GetAtoms()) / heavy) if heavy else 0.0]
    return row, ok


def classify(row):
    """The species class a feature row describes, for the reference panel."""
    anion, cation, zwitterion = row[11], row[12], row[13]
    return "zwitterion" if zwitterion else "anion" if anion else "cation" if cation else "neutral"


def maccs_for(smiles):
    """The 167 MACCS structural keys of one compound, as bits.

    These are the 2D structural fingerprint the group counts above cannot be: a count says how many carboxylic acids
    a molecule has, a key says which of 166 defined substructural patterns it contains. MACCS is used rather than a
    Morgan bit vector because its keys are defined patterns with names, so a key that carries a model can be read
    back as chemistry, and because 167 columns can be deduplicated in one pass where 2048 cannot.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(MACCS_BITS, dtype=np.float32)
    return np.frombuffer(MACCSkeys.GenMACCSKeys(mol).ToBitString().encode(), dtype=np.uint8)[:MACCS_BITS] - ord("0")


def rows_for(chunk):
    return [row_for(s) for s in chunk], np.array([maccs_for(s) for s in chunk], dtype=np.float32)


if __name__ == "__main__":
    db = Path(sys.argv[1])
    out = db.parent

    # ---- the table must reproduce known chemistry before anything downstream reads it --------------------------
    panel, wrong = [], 0
    for name, smiles, expected in PANEL:
        got = row_for(smiles)
        if got is None:
            sys.exit(f"ionization: the reference SMILES of {name} does not parse")
        row, _ = got
        mol = Chem.MolFromSmiles(smiles)
        found = classify(row)
        wrong += found != expected
        panel.append({"drug": name, "expected": expected, "found": found,
                      "ok": found == expected, "net charge": round(row[0], 2),
                      "logD 7.4": round(row[8], 2), "logP neutral": round(Crippen.MolLogP(mol), 2),
                      "sites": "; ".join(f"{s[4]} pKa {s[2]:.1f}" for s in sites_of(mol))})
    correct = 1 - wrong / len(PANEL)
    print(f"reference panel: {len(PANEL) - wrong} of {len(PANEL)} drugs in the right class at pH {PH} "
          f"({correct:.0%})", flush=True)
    for entry in panel:
        if not entry["ok"]:
            print(f"    wrong: {entry['drug']} expected {entry['expected']}, found {entry['found']} "
                  f"({entry['sites']})", flush=True)
    if correct < PANEL_MIN_CORRECT:
        sys.exit(f"ionization: the site table places only {correct:.0%} of the reference panel in the right class, "
                 f"below the {PANEL_MIN_CORRECT:.0%} this stage requires. The features are not written.")

    # ---- every compound --------------------------------------------------------------------------------------
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    columns = [r[1] for r in con.execute("PRAGMA table_info(compounds)")]
    smiles_column = next((c for c in ("canonical_smiles", "smiles", "smiles_canonical") if c in columns), None)
    if smiles_column is None:
        sys.exit(f"compounds has no SMILES column (columns: {', '.join(columns)})")
    compounds = pd.read_sql(f"SELECT compound_id, name, {smiles_column} AS smiles FROM compounds "
                            "WHERE parse_ok = 1 ORDER BY compound_id", con)
    con.close()
    compounds = compounds[compounds.smiles.notna() & (compounds.smiles.str.len() > 0)].reset_index(drop=True)
    if compounds.empty:
        sys.exit("no compound with a SMILES string: nothing to ionize")

    started = time.time()
    smiles = compounds.smiles.tolist()
    chunks = [smiles[i:i + 256] for i in range(0, len(smiles), 256)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parts = list(pool.map(rows_for, chunks))
    results = [row for part, _ in parts for row in part]
    maccs_all = np.vstack([keys for _, keys in parts]).astype(np.float32)
    # A key that almost never fires, or almost always does, separates nothing: it is dropped here rather than left
    # for a model to discover, and the kept keys are named by their MACCS index so one can be looked up.
    share = maccs_all.mean(0)
    maccs_keep = np.flatnonzero((share >= MACCS_PREVALENCE) & (share <= 1.0 - MACCS_PREVALENCE))
    maccs = np.ascontiguousarray(maccs_all[:, maccs_keep])
    maccs_names = [f"MACCS key {int(i)}" for i in maccs_keep]
    elapsed = time.time() - started
    print(f"MACCS keys: {len(maccs_keep)} of {MACCS_BITS} kept at prevalence "
          f"{MACCS_PREVALENCE:.0%} to {1 - MACCS_PREVALENCE:.0%}", flush=True)

    unparsed = [i for i, r in enumerate(results) if r is None]
    unsanitized = [i for i, r in enumerate(results) if r is not None and not r[1]]
    features = np.full((len(results), len(FEATURES)), np.nan, dtype=np.float32)
    for i, result in enumerate(results):
        if result is not None:
            features[i] = result[0]
    print(f"{len(results) - len(unparsed)} compounds given a charge state; {len(unparsed)} did not parse, "
          f"{len(unsanitized)} kept their neutral form because the charged one would not sanitize", flush=True)

    # ---- Toma's check: how far the ionized descriptors move from the neutral ones ----------------------------
    logp_shift = features[:, FEATURES.index("Lipophilicity shift on ionization")]
    ionized_logp = features[:, FEATURES.index("Lipophilicity, ionized")]
    neutral_logp = ionized_logp - logp_shift
    usable = np.isfinite(ionized_logp) & np.isfinite(neutral_logp)
    correlation = float(np.corrcoef(neutral_logp[usable], ionized_logp[usable])[0, 1]) if usable.sum() > 2 else np.nan
    charged = features[:, FEATURES.index("Is neutral")] == 0
    print(f"lipophilicity on the neutral and the ionized species correlates {correlation:.3f} over all compounds; "
          f"{int(charged.sum())} of {len(features)} carry a charge at pH {PH}", flush=True)

    meta = {"ph": PH, "compounds": int(len(compounds)), "features": FEATURES, "classes": list(CLASSES),
            "smiles_column": smiles_column, "site_patterns": len(SITES), "group_patterns": len(GROUPS),
            "second_ionization_reach": SECOND_IONIZATION_REACH, "dominant_occupancy": DOMINANT,
            "panel_correct": float(correct), "panel_size": len(PANEL),
            "neutral_vs_ionized_logp_correlation": correlation,
            "compounds_charged": int(charged.sum()), "unparsed": len(unparsed), "unsanitized": len(unsanitized),
            "maccs_names": maccs_names, "maccs_bits": MACCS_BITS, "maccs_prevalence": MACCS_PREVALENCE,
            "maccs_kept": len(maccs_keep),
            "pka_source": "the curated site table of this stage, specific patterns before generic, with a "
                          "second-ionization correction; no ChemAxon and no ChEMBL property is used",
            "logd": "logP(neutral) + log10(neutral fraction at pH 7.4)",
            "fitted_on": "no endpoint: substructure matching and tabulated pKa only, so this cannot leak a target"}
    tensors = {"compound_id": compounds.compound_id.to_numpy(np.int64), "features": features, "maccs": maccs}
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, out / "ionization.safetensors",
              metadata={"info": json.dumps(meta, sort_keys=True)})
    back = load_file(out / "ionization.safetensors")    # safetensors scrambles non-contiguous arrays: read it back
    if not np.allclose(back["features"], features, equal_nan=True) \
            or not np.allclose(back["maccs"], maccs) \
            or not np.array_equal(back["compound_id"], tensors["compound_id"]):
        sys.exit("ionization.safetensors does not read back as written: the array layout was scrambled")

    held = pd.DataFrame({"feature": FEATURES,
                         "compounds with a value": np.isfinite(features).sum(0),
                         "mean": np.nanmean(features, 0), "sd": np.nanstd(features, 0),
                         "minimum": np.nanmin(features, 0), "maximum": np.nanmax(features, 0)})
    summary = pd.DataFrame(
        [["pH", f"{PH} (blood)"],
         ["Compounds", f"{len(compounds)} (column {smiles_column} of compounds, parse_ok = 1)"],
         ["Charged at this pH", f"{int(charged.sum())} of {len(features)} ({charged.mean():.1%})"],
         ["Site patterns", f"{len(SITES)}, specific before generic, first match owns the atom"],
         ["Group counts", f"{len(GROUPS)} exact substructure counts, independent of any pKa estimate"],
         ["MACCS keys", f"{len(maccs_keep)} of {MACCS_BITS} kept (present in {MACCS_PREVALENCE:.0%} to "
                        f"{1 - MACCS_PREVALENCE:.0%} of the compounds); the 2D structural fingerprint, written as "
                        f"its own tensor so it bypasses the pairwise correlation filter"],
         ["Reference panel", f"{len(PANEL) - wrong} of {len(PANEL)} drugs in the right class ({correct:.0%}); "
                             f"this stage requires {PANEL_MIN_CORRECT:.0%}"],
         ["logD 7.4", f"logP(neutral) + log10(neutral fraction + zwitterion fraction / 10^{ZWITTERION_PENALTY:g}), "
                      f"so a zwitterion partitions {ZWITTERION_PENALTY:g} log units below the uncharged form "
                      f"instead of not at all"],
         ["Neutral against ionized lipophilicity", f"correlation {correlation:.3f} (Toma 2019 report below 0.70 "
                                                   f"on their set)"],
         ["pKa source", "the curated table in this script; ChemAxon and the ChEMBL property fields are not used"],
         ["Second ionization", f"two sites of one sign within {SECOND_IONIZATION_REACH} bonds: the weaker gives up "
                               f"{min(SECOND_IONIZATION_COST.values())} to {max(SECOND_IONIZATION_COST.values())} "
                               f"pKa units"],
         ["Known limitation", "ring substituents do not shift the pKa of the group they sit on, so an activated "
                              "phenol such as a nitrophenol is treated as a plain phenol and comes out too neutral"],
         ["Endpoint read", "none: substructure matching and tabulated pKa only"],
         ["Time", f"{elapsed / 60:.1f} min on {WORKERS} workers"]],
        columns=["Item", "Value"])
    table = pd.DataFrame([{"site": n, "class": k, "SMARTS": s, "pKa": p, "sd": d} for n, k, s, p, d in SITES])
    with pd.ExcelWriter(out / "ionization.xlsx") as xl:
        summary.to_excel(xl, sheet_name="Source", index=False)
        pd.DataFrame(panel).to_excel(xl, sheet_name="Reference panel", index=False)
        table.to_excel(xl, sheet_name="Site table", index=False)
        held.to_excel(xl, sheet_name="Features", index=False)
        pd.concat([compounds, pd.DataFrame(features, columns=FEATURES)], axis=1) \
            .to_excel(xl, sheet_name="Compounds", index=False)
    print(f"ionization: {len(compounds)} compounds at pH {PH}, {len(FEATURES)} features "
          f"({len(SITES)} site patterns, {len(GROUPS)} group counts), reference panel {correct:.0%} correct, "
          f"{elapsed / 60:.1f} min -> ionization.safetensors, ionization.xlsx")
