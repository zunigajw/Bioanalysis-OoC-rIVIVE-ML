-- Data Pipeline: database schema (SQLite), created empty by Makefile before the scripts run.
PRAGMA foreign_keys = ON;

-- Source and version of each block of data.
CREATE TABLE sources (
  source        TEXT PRIMARY KEY,   -- compound_list, RDKit, ChEMBL, ICE
  version       TEXT,
  retrieved_utc TEXT,
  location      TEXT
);

-- rdkit_features.py: data/compound_list.csv standardised with RDKit.
CREATE TABLE compounds (
  compound_id      INTEGER PRIMARY KEY,                         -- row number in the compound list
  name             TEXT NOT NULL,
  smiles_input     TEXT NOT NULL,
  canonical_smiles TEXT,
  inchikey         TEXT,                                        -- used to search ChEMBL and ICE
  parse_ok         INTEGER NOT NULL CHECK (parse_ok IN (0, 1)),
  duplicate_of     INTEGER REFERENCES compounds (compound_id)   -- earlier ID with the same InChIKey
);

CREATE TABLE rdkit_descriptors (
  compound_id INTEGER NOT NULL REFERENCES compounds (compound_id),
  descriptor  TEXT NOT NULL,
  value       REAL,
  PRIMARY KEY (compound_id, descriptor)
);

CREATE TABLE morgan_fingerprints (
  compound_id INTEGER PRIMARY KEY REFERENCES compounds (compound_id),
  radius      INTEGER NOT NULL,
  n_bits      INTEGER NOT NULL,
  on_bits     TEXT NOT NULL,   -- space-separated indices of the bits set to 1
  bitstring   TEXT NOT NULL    -- n_bits characters of 0/1, bit 0 first
);

-- chembl.py: matched molecule, mechanism targets, individual ADME parameters and binding.
CREATE TABLE chembl_molecules (
  compound_id        INTEGER PRIMARY KEY REFERENCES compounds (compound_id),
  molecule_chembl_id TEXT,
  pref_name          TEXT,
  max_phase          REAL,
  match_method       TEXT NOT NULL   -- inchikey, inchikey_connectivity, name, synonym, not_found
);

CREATE TABLE chembl_mechanisms (
  compound_id         INTEGER NOT NULL REFERENCES compounds (compound_id),
  mec_id              INTEGER NOT NULL,
  molecule_chembl_id  TEXT NOT NULL,
  mechanism_of_action TEXT,
  action_type         TEXT,
  target_chembl_id    TEXT,
  target_pref_name    TEXT,
  target_type         TEXT,
  target_organism     TEXT,
  PRIMARY KEY (compound_id, mec_id)
);

-- Individual ADME parameters (human assays only), one row per reported value.
CREATE TABLE chembl_adme (
  compound_id        INTEGER NOT NULL REFERENCES compounds (compound_id),
  activity_id        INTEGER NOT NULL,
  molecule_chembl_id TEXT NOT NULL,
  adme_group         TEXT NOT NULL CHECK (adme_group IN ('Absorption', 'Distribution', 'Metabolism', 'Excretion')),
  parameter          TEXT NOT NULL,   -- ChEMBL standard_type, e.g. F, Fu, CL, T1/2, CL_renal
  relation           TEXT,            -- =, <, >, ~
  value              REAL,
  upper_value        REAL,            -- upper end when a range was reported
  units              TEXT,
  error_reported     TEXT,            -- SD / SEM / CI exactly as reported in ChEMBL; never calculated
  assay_chembl_id    TEXT,
  assay_description  TEXT,
  assay_organism     TEXT,
  assay_format       TEXT,            -- ChEMBL BAO format, e.g. organism-based, microsome, cell-based
  system             TEXT NOT NULL CHECK (system IN ('in vivo', 'in vitro', 'unspecified')),
  -- Study details exactly as ChEMBL reports them (value first, then assay); blank when not given.
  dosed_drug         TEXT,            -- drug actually given, e.g. a salt, prodrug or the parent of a metabolite
  interacting_drug   TEXT,            -- co-administered drug
  health_status      TEXT,            -- e.g. healthy, cancer
  gender             TEXT,
  n_subjects         TEXT,
  age_range          TEXT,
  dietary_status     TEXT,            -- fed / fasting
  dose               TEXT,
  route              TEXT,
  regimen            TEXT,            -- single / multiple dose
  formulation        TEXT,
  sample_tissue      TEXT,            -- plasma, urine, bile
  document_chembl_id TEXT,
  PRIMARY KEY (compound_id, activity_id)
);

-- Binding records (assay type B) that have a pChEMBL value.
CREATE TABLE chembl_binding (
  compound_id        INTEGER NOT NULL REFERENCES compounds (compound_id),
  activity_id        INTEGER NOT NULL,
  molecule_chembl_id TEXT NOT NULL,
  assay_chembl_id    TEXT,
  assay_description  TEXT,
  standard_type      TEXT,
  standard_relation  TEXT,
  standard_value     REAL,
  standard_units     TEXT,
  pchembl_value      REAL,
  target_chembl_id   TEXT,
  target_pref_name   TEXT,
  target_organism    TEXT,
  document_chembl_id TEXT,
  PRIMARY KEY (compound_id, activity_id)
);

CREATE VIEW chembl_target_summary AS
  SELECT compound_id, target_chembl_id, target_pref_name, target_organism,
         COUNT(*) AS n_activities, AVG(pchembl_value) AS mean_pchembl, MAX(pchembl_value) AS max_pchembl
  FROM chembl_binding
  GROUP BY compound_id, target_chembl_id;

-- ice.py: plasma fraction unbound used by the ICE IVIVE tool (httk measured, OPERA predicted).
CREATE TABLE ice_fraction_unbound (
  ice_id         INTEGER PRIMARY KEY,
  compound_id    INTEGER NOT NULL REFERENCES compounds (compound_id),
  assay          TEXT NOT NULL,   -- e.g. 'httk, Human Plasma Fraction Unbound'
  endpoint       TEXT NOT NULL,   -- Fu, or Applicability_Domain for OPERA
  value          REAL,
  unit           TEXT,
  species        TEXT,
  reference      TEXT,
  substance_name TEXT,
  dtxsid         TEXT,
  casrn          TEXT,
  ice_inchikey   TEXT NOT NULL,   -- qsarReadyId returned by ICE
  match_method   TEXT NOT NULL    -- inchikey or inchikey_connectivity
);

-- chromatography.py: QSRR retention data. Inputs in data/: Peaks, Inlet Parameters, Pressure and Temperature,
-- Column Inventory, QQQ LC Methods and QSRR Working Spreadsheet (analyte -> compound).
CREATE TABLE lc_columns (
  column_id         INTEGER PRIMARY KEY,   -- Column ID in Column Inventory.xlsx
  vendor            TEXT,
  description       TEXT,                  -- as written in the inventory
  part_number       TEXT,
  stationary_phase  TEXT,                  -- Biphenyl, C18, HILIC, Amide HILIC
  length_mm         REAL,
  inner_diameter_mm REAL,
  particle_um       REAL,
  particle_type     TEXT,                  -- fully porous / superficially porous
  total_porosity    REAL                   -- epsilon in V0 = pi r^2 L epsilon
);

-- One chromatographic method = gradient program (inlet file) + column + mobile-phase additive.
CREATE TABLE lc_methods (
  method_id            INTEGER PRIMARY KEY,
  method               TEXT NOT NULL UNIQUE,   -- '<inlet file> | Column <id> | <additive>'
  inlet_file           TEXT NOT NULL,
  column_id            INTEGER REFERENCES lc_columns (column_id),
  additive             TEXT NOT NULL,
  reversed_phase       INTEGER NOT NULL CHECK (reversed_phase IN (0, 1)),
  organic_solvent      TEXT,
  flow_ml_min          REAL,
  initial_organic_pct  REAL,
  initial_hold_min     REAL,                   -- end of the initial hold
  gradient_end_min     REAL,
  final_organic_pct    REAL,
  gradient_curve       TEXT,                   -- Waters curve of the ramp: 5 convex, 6 linear, 7 concave
  gradient_table       TEXT,                   -- time min / % organic (curve), as in the inlet file
  column_temperature_c REAL,
  void_volume_ml       REAL,                   -- V0 = pi r^2 L epsilon
  void_time_min        REAL,                   -- t0 = V0 / F
  dwell_volume_ml      REAL,                   -- V_D of the LC system
  dwell_time_min       REAL,                   -- t_D = V_D / F
  gradient_time_min    REAL,                   -- t_G = gradient end - initial hold end
  delta_phi            REAL,                   -- change in organic fraction over the ramp
  gradient_volume_cv   REAL,                   -- t_G F / V0 (gradient volume in column volumes)
  k_star               REAL,                   -- t_G F / (V0 delta_phi S)
  pressure_median_psi  REAL                    -- median over its data files of the mean system pressure
);

-- One row per row of Inlet Parameters.xlsx: how its data files were matched to a column and a method.
CREATE TABLE lc_runs (
  run_id                INTEGER PRIMARY KEY,   -- row number in Inlet Parameters.xlsx
  batch                 TEXT NOT NULL,
  inlet_file            TEXT NOT NULL,
  sample_comment        TEXT,                  -- verbatim
  column_comment        TEXT,                  -- verbatim
  column_valve          TEXT,
  method_id             INTEGER REFERENCES lc_methods (method_id),
  column_match          TEXT,                  -- how the column was identified
  additive_source       TEXT,                  -- where the mobile-phase additive was read
  lc_methods_sheet      TEXT,                  -- QQQ LC Methods sheet(s) for this inlet file and workbook
  lc_methods_column_id  TEXT,                  -- column ID(s) listed there
  lc_methods_note       TEXT,                  -- where QQQ LC Methods and the sample list disagree
  n_data_files          INTEGER
);

CREATE TABLE lc_data_files (
  data_file                  TEXT PRIMARY KEY,
  run_id                     INTEGER NOT NULL REFERENCES lc_runs (run_id),
  pressure_min_psi           REAL,
  pressure_mean_psi          REAL,
  pressure_max_psi           REAL,
  column_temperature_mean_c  REAL,
  sample_temperature_mean_c  REAL
);

CREATE TABLE lc_analytes (
  analyte                    TEXT PRIMARY KEY,   -- name in Peaks.xlsx
  compound_id                INTEGER REFERENCES compounds (compound_id),
  labelled_internal_standard INTEGER NOT NULL CHECK (labelled_internal_standard IN (0, 1)),
  structure_source           TEXT
);

-- One row per peak (data file x analyte). % organic is read from the gradient table (Waters curve shapes) at the
-- peak start (RT - W/2), apex (RT) and end (RT + W/2): as programmed at that time, and at the column outlet
-- (programmed at t - t0 - t_D).
CREATE TABLE lc_peaks (
  data_file                 TEXT NOT NULL REFERENCES lc_data_files (data_file),
  analyte                   TEXT NOT NULL REFERENCES lc_analytes (analyte),
  run_id                    INTEGER NOT NULL REFERENCES lc_runs (run_id),
  method_id                 INTEGER NOT NULL REFERENCES lc_methods (method_id),
  compound_id               INTEGER REFERENCES compounds (compound_id),
  rt_min                    REAL NOT NULL,
  peak_width_min            REAL,              -- tangent baseline width W
  half_width_min            REAL,
  organic_at_rt_peaks_pct   REAL,              -- '% Organic at RT' as in Peaks.xlsx
  organic_programmed_start_pct REAL,
  organic_programmed_apex_pct  REAL,
  organic_programmed_end_pct   REAL,
  organic_outlet_start_pct  REAL,
  organic_outlet_apex_pct   REAL,
  organic_outlet_end_pct    REAL,
  k_app                     REAL,              -- (RT - t0 - t_D) / t0
  elution_segment           TEXT,              -- of the outlet time: initial hold, gradient, final hold, return
  flag                      TEXT,              -- as in Peaks.xlsx
  left_out                  TEXT,              -- why the peak is not used by the model; NULL = used
  PRIMARY KEY (data_file, analyte)
);

-- Each method projected onto the reference method: k_app(reference) = intercept + slope k_app(method), fitted on
-- the compounds both methods share (medians over replicate injections).
CREATE TABLE lc_common_scale (
  method_id            INTEGER PRIMARY KEY REFERENCES lc_methods (method_id),
  reference_method_id  INTEGER NOT NULL REFERENCES lc_methods (method_id),
  n_shared             INTEGER NOT NULL,
  intercept            REAL,
  slope                REAL,
  r2                   REAL,
  used                 INTEGER NOT NULL CHECK (used IN (0, 1))
);
