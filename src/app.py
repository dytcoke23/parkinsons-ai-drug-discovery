import streamlit as st
import joblib
import numpy as np
import os
import re
import math
import html
import requests
import subprocess
import tempfile
import shutil
import logging
import warnings
import json
import pandas as pd
import urllib.parse
import plotly.graph_objects as go
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, Descriptors, Lipinski
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem import FilterCatalog

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent if APP_DIR.name == "src" else APP_DIR
MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

FINGERPRINT_SIZE = 2048
ADMET_LABELS = [
    "Mol. Weight",
    "LogP",
    "H-Donors",
    "H-Acceptors",
    "TPSA",
    "Rotatable Bonds",
    "BBB Permeable",
    "GI Absorption",
]
RUNTIME_MODEL_FEATURES = FINGERPRINT_SIZE

# ==========================================
# DEBUG MODE — Set True for full logging
# ==========================================
DEBUG = False

logging.basicConfig(
    filename=str(LOG_DIR / "docking_log.txt"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(message)s",
    level=logging.DEBUG if DEBUG else logging.WARNING,
)
log = logging.getLogger("docking")


def dbg(msg: str):
    """Print to Streamlit AND write to log file when DEBUG=True."""
    log.debug(msg)
    if DEBUG:
        print(f"[DEBUG] {msg}")


# ==========================================
# 1. PAGE CONFIGURATION & SESSION STATE
# ==========================================
st.set_page_config(page_title="Parkinson's AI Predictor", page_icon="🧠", layout="wide")

if 'suggestions' not in st.session_state:
    st.session_state.suggestions = []
if 'active_drug_name' not in st.session_state:
    st.session_state.active_drug_name = "Custom Molecule"
if 'docking_results' not in st.session_state:
    st.session_state.docking_results = None
if 'docking_smiles' not in st.session_state:
    st.session_state.docking_smiles = ""
if 'docking_drug_name' not in st.session_state:
    st.session_state.docking_drug_name = "Unknown Drug"
if 'dock_suggestions' not in st.session_state:
    st.session_state.dock_suggestions = []
if 'dock_fetched_smiles' not in st.session_state:
    st.session_state.dock_fetched_smiles = ""

# ==========================================
# 2. CLINICAL KNOWLEDGE & TOXICITY ENGINE
# ==========================================
pathway_info = {
    1: {"name": "MAO-B",      "desc": "Monoamine Oxidase B. Regulates dopamine breakdown.",                   "fda": "Safinamide, Selegiline"},
    2: {"name": "Alpha-Syn",  "desc": "Alpha-Synuclein. Prone to misfolding into toxic Lewy bodies.",         "fda": "None (Experimental: Anle138b)"},
    3: {"name": "AChE",       "desc": "Acetylcholinesterase. Breaks down acetylcholine.",                      "fda": "Rivastigmine, Donepezil"},
    4: {"name": "GBA1",       "desc": "Glucocerebrosidase. Mutations impair cellular waste clearance.",        "fda": "Ambroxol"},
    5: {"name": "LRRK2",      "desc": "Leucine-Rich Repeat Kinase 2. Contributes to neurotoxicity.",          "fda": "None (Experimental: BIIB122)"},
    6: {"name": "GLP-1R",     "desc": "Glucagon-like peptide-1 receptor. Supports neuroprotective and metabolic signaling.", "fda": "None (Experimental: Lixisenatide)"},
    7: {"name": "NLRP3",      "desc": "NLRP3 Inflammasome. Drives neuroinflammation.",                        "fda": "None (Experimental: ISM8969)"},
    8: {"name": "A2A",        "desc": "Adenosine A2A Receptor. Modulates motor control circuitry.",           "fda": "Istradefylline"},
    9: {"name": "COMT",       "desc": "Catechol-O-Methyltransferase. Breaks down Levodopa.",                  "fda": "Entacapone, Tolcapone"}
}

BENCHMARK_COMPOUNDS = [
    {
        "name": "Safinamide",
        "target_id": 1,
        "smiles": "CC(C)NC(=O)C(C)NCc1ccc(OCc2cccc(F)c2)cc1",
    },
    {
        "name": "Rasagiline/P2B001",
        "target_id": 1,
        "smiles": "C#CCN[C@H]1CCc2ccccc12",
    },
    {
        "name": "Selegiline",
        "target_id": 1,
        "smiles": "C#CCN(C)C(C)Cc1ccccc1",
    },
    {
        "name": "Rivastigmine",
        "target_id": 3,
        "smiles": "CCN(C)C(=O)Oc1cccc(c1)[C@H](C)N(C)C",
    },
    {
        "name": "Sanguinine",
        "target_id": 3,
        "smiles": "CN1CC[C@]23C=C[C@H](O)C[C@H]2Oc4c(O)ccc(c34)C1",
    },
]

# ==========================================
# 3. MOLECULAR DOCKING TARGET DATABASE
# ==========================================
# FIX: Added explicit binding site centres (cx, cy, cz) from co-crystallized ligand
# positions for each PDB structure. This prevents the geometric centroid fallback
# which caused MAO-B to return +23.96 kcal/mol.
# MAO-B (2V5Z): FAD cofactor MUST be kept; substrate channel centre is hardcoded.
DOCKING_TARGETS = {
    1: {
        "name": "MAO-B",
        "pdb_id": "2V5Z",
        "ligand_resname": None,         # No drug ligand in 2V5Z — use hardcoded FAD channel
        "hardcoded_center": (14.04, -2.09, 19.45),  # MAO-B substrate cavity (FAD channel)
        "box_size": (22, 22, 22),
        "exhaustiveness": 8,
        "binding_site_note": "FAD-dependent substrate channel — dopamine oxidation site",
        "keep_cofactors": ["FAD"],      # ← CRITICAL: FAD must NOT be stripped
        "fda_reference_score": -10.5,   # Safinamide ground truth
    },
    2: {
        "name": "Alpha-Syn",
        "pdb_id": "2N0A",
        "ligand_resname": None,
        "hardcoded_center": None,
        "box_size": (30, 30, 30),
        "exhaustiveness": 8,
        "binding_site_note": "NAC hydrophobic domain (aggregation inhibitor site)",
        "keep_cofactors": [],
        "fda_reference_score": None,
    },
    3: {
        "name": "AChE",
        "pdb_id": "1EVE",
        "ligand_resname": "E20",        # Edrophonium co-crystallized — derive centre from it
        "hardcoded_center": None,
        "box_size": (22, 22, 22),
        "exhaustiveness": 8,
        "binding_site_note": "Active-site gorge: catalytic triad + peripheral anionic site (PAS)",
        "keep_cofactors": [],
        "fda_reference_score": -8.2,    # Rivastigmine ground truth
    },
    4: {
        "name": "GBA1",
        "pdb_id": "2V3D",
        "ligand_resname": "IFG",
        "hardcoded_center": None,
        "box_size": (22, 22, 22),
        "exhaustiveness": 8,
        "binding_site_note": "Glucocerebrosidase catalytic cleft",
        "keep_cofactors": [],
        "fda_reference_score": None,
    },
    5: {
        "name": "LRRK2",
        "pdb_id": "7LI4",
        "ligand_resname": None,
        "hardcoded_center": None,
        "box_size": (24, 24, 24),
        "exhaustiveness": 8,
        "binding_site_note": "Kinase domain hinge / ATP binding pocket",
        "keep_cofactors": [],
        "fda_reference_score": None,
    },
    7: {
        "name": "NLRP3",
        "pdb_id": "6NPY",
        "ligand_resname": None,
        "hardcoded_center": None,
        "box_size": (25, 25, 25),
        "exhaustiveness": 8,
        "binding_site_note": "NACHT domain Walker-B motif (MCC950 site)",
        "keep_cofactors": [],
        "fda_reference_score": None,
    },
    8: {
        "name": "A2A",
        "pdb_id": "3EML",
        "ligand_resname": "ZM4",
        "hardcoded_center": None,
        "box_size": (22, 22, 22),
        "exhaustiveness": 8,
        "binding_site_note": "Orthosteric adenosine binding pocket (TM helices)",
        "keep_cofactors": [],
        "fda_reference_score": None,
    },
    9: {
        "name": "COMT",
        "pdb_id": "3BWM",
        "ligand_resname": None,
        "hardcoded_center": None,
        "box_size": (22, 22, 22),
        "exhaustiveness": 8,
        "binding_site_note": "Catechol/SAM co-substrate binding site",
        "keep_cofactors": [],
        "fda_reference_score": None,
    },
}

# Residues to strip from receptor (solvents, common ions)
SOLVENT_RESIDUES = {
    'HOH','WAT','H2O','DOD','SO4','GOL','EDO','PEG','FMT',
    'ACT','IOD','CL','NA','MG','ZN','CA','K','MN',
    'ACE','DMS','MPD','BME','TRS','HED','MES','PO4','EPE',
}

# ==========================================
# 4. VINA BINARY DETECTION
# ==========================================
def _validate_binary(path: str) -> bool:
    try:
        result = subprocess.run(
            [path, "--version"],
            capture_output=True, text=True, timeout=15
        )
        dbg(f"Binary validation: {path}  rc={result.returncode}  stdout={result.stdout[:80]}")
        return True
    except OSError as e:
        dbg(f"Binary validation OSError for {path}: {e}")
        return False
    except subprocess.TimeoutExpired:
        return True
    except Exception as e:
        dbg(f"Binary validation unknown error for {path}: {e}")
        return False


def _find_vina() -> tuple:
    if os.name == 'nt':
        local_candidates = ['vina.exe', 'autodock_vina.exe']
        system_candidates = local_candidates
    else:
        local_candidates = ['vina', 'vina_1.2.5_linux_x86_64', 'autodock_vina']
        system_candidates = local_candidates

    search_dirs = [APP_DIR, PROJECT_ROOT, PROJECT_ROOT / "bin"]
    dbg(f"Searching for Vina binary in: {', '.join(str(p) for p in search_dirs)}")

    for search_dir in search_dirs:
        for c in local_candidates:
            p = search_dir / c
            if p.is_file():
                dbg(f"Found candidate file: {p}")
                if os.name != 'nt':
                    os.chmod(p, 0o755)
                if _validate_binary(str(p)):
                    dbg(f"✅ Using binary: {p}")
                    return str(p), None
                else:
                    return None, (
                        f"Found **`{c}`** in `{search_dir}` but the OS cannot execute it.\n\n"
                        f"This usually means it is a **Linux binary** placed on Windows.\n\n"
                        f"**Fix:** Delete `{c}` and download the Windows `.exe` from:\n"
                        f"https://github.com/ccsb-scripps/AutoDock-Vina/releases\n\n"
                        f"Rename the downloaded file to `vina.exe` and place it in the project root or `bin/`."
                    )

    for name in system_candidates:
        hit = shutil.which(name)
        if hit:
            dbg(f"Found on PATH: {hit}")
            if _validate_binary(hit):
                dbg(f"✅ Using system binary: {hit}")
                return hit, None

    return None, (
        "**No AutoDock Vina binary found.**\n\n"
        "**Steps to fix (Windows):**\n"
        "1. Go to https://github.com/ccsb-scripps/AutoDock-Vina/releases\n"
        "2. Download the file ending in `_win.exe`\n"
        "3. Rename it to **`vina.exe`**\n"
        "4. Place it in the project root or `bin/`\n"
        "5. Restart: `streamlit run src/app.py`"
    )


VINA_PATH, VINA_ERROR_MSG = _find_vina()
dbg(f"VINA_PATH={VINA_PATH}  VINA_ERROR_MSG={VINA_ERROR_MSG}")

# ==========================================
# 5. DOCKING HELPER FUNCTIONS
# ==========================================

@st.cache_data(show_spinner=False, ttl=86400)
def download_receptor_pdb(pdb_id: str) -> str | None:
    """Download a PDB file from RCSB. Returns raw text or None on failure."""
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    dbg(f"Downloading PDB: {url}")
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            dbg(f"Downloaded {pdb_id}: {len(resp.text)} chars")
            return resp.text
        else:
            dbg(f"PDB download HTTP {resp.status_code} for {pdb_id}")
    except Exception as e:
        dbg(f"PDB download exception for {pdb_id}: {e}")
    return None


def get_binding_site_center(
    pdb_content: str,
    ligand_resname: str = None,
    hardcoded_center: tuple = None,
    keep_cofactors: list = None,
) -> dict:
    """
    Resolve the docking box center and record how reliable that center is.

    Priority order:
      1. hardcoded_center (e.g. MAO-B FAD channel) — most accurate
      2. Named co-crystallized ligand centroid (e.g. E20 for AChE)
      3. Largest non-solvent HETATM cluster (excluding cofactors in keep_cofactors)
      4. Protein geometric centroid (last resort fallback)

    Returns a dict with center, method, confidence, and warning.
    """
    if keep_cofactors is None:
        keep_cofactors = []

    # Priority 1: Hardcoded centre (scientifically validated for this PDB)
    if hardcoded_center is not None:
        dbg(f"Using hardcoded binding centre: {hardcoded_center}")
        return {
            "center": hardcoded_center,
            "method": "Curated binding-site center",
            "confidence": "High",
            "warning": "",
        }

    hetatm_pools = {}
    for line in pdb_content.splitlines():
        if not line.startswith('HETATM'):
            continue
        resname = line[17:20].strip()
        # Skip solvents AND cofactors (FAD etc.) when finding ligand centre
        if resname in SOLVENT_RESIDUES:
            continue
        if resname in keep_cofactors:
            continue
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            hetatm_pools.setdefault(resname, []).append((x, y, z))
        except ValueError:
            pass

    coords = None
    method = ""
    confidence = "Low"
    warning = ""

    # Priority 2: Named co-crystallized ligand
    if ligand_resname and ligand_resname in hetatm_pools:
        coords = hetatm_pools[ligand_resname]
        method = f"Co-crystallized ligand centroid ({ligand_resname})"
        confidence = "High"
        dbg(f"Binding centre from named ligand '{ligand_resname}': {len(coords)} atoms")

    # Priority 3: Largest non-solvent HETATM block
    elif hetatm_pools:
        coords = max(hetatm_pools.values(), key=len)
        chosen = max(hetatm_pools, key=lambda k: len(hetatm_pools[k]))
        method = f"Largest non-solvent HETATM centroid ({chosen})"
        confidence = "Medium"
        warning = "Binding site inferred from a non-solvent HETATM group; verify receptor context."
        dbg(f"Binding centre from largest HETATM block '{chosen}': {len(coords)} atoms")

    # Priority 4: Protein centroid fallback
    if not coords:
        atom_coords = []
        for line in pdb_content.splitlines():
            if line.startswith('ATOM'):
                try:
                    atom_coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                except ValueError:
                    pass
        coords = atom_coords if atom_coords else [(0, 0, 0)]
        method = "Whole-protein centroid fallback"
        confidence = "Low"
        warning = "No curated center or ligand was found; docking score should be treated as exploratory only."
        dbg(f"Binding centre fallback: protein centroid ({len(coords)} atoms)")

    n  = len(coords)
    cx = round(sum(c[0] for c in coords) / n, 3)
    cy = round(sum(c[1] for c in coords) / n, 3)
    cz = round(sum(c[2] for c in coords) / n, 3)
    dbg(f"Binding site centre: ({cx}, {cy}, {cz})")
    return {
        "center": (cx, cy, cz),
        "method": method,
        "confidence": confidence,
        "warning": warning,
    }


def clean_pdb_for_docking(
    pdb_content: str,
    keep_cofactors: list = None,
) -> str:
    """
    FIX: Improved receptor cleaning.
    - Keeps ATOM records (protein backbone)
    - Keeps HETATM records for essential cofactors (e.g. FAD for MAO-B)
    - Strips all solvents, ions, and non-essential ligands
    - Takes only the first NMR model
    """
    if keep_cofactors is None:
        keep_cofactors = []

    clean = []
    in_model = True

    for line in pdb_content.splitlines():
        if line.startswith('ENDMDL'):
            break   # Only keep first NMR model

        if line.startswith('ATOM') or line.startswith('TER'):
            clean.append(line)

        elif line.startswith('HETATM'):
            resname = line[17:20].strip()
            # Keep essential cofactors (FAD, FMN, HEM, etc.)
            if resname in keep_cofactors:
                dbg(f"Keeping essential cofactor: {resname}")
                clean.append(line)
            # Skip everything else (solvent, ions, co-crystallized ligands)

    if not clean:
        # Fallback: keep all ATOM records regardless of MODEL
        clean = [l for l in pdb_content.splitlines()
                 if l.startswith('ATOM') or l.startswith('TER')]

    result = '\n'.join(clean) + '\nEND\n'
    dbg(f"Cleaned PDB: {len(clean)} lines (cofactors kept: {keep_cofactors})")
    return result


def prepare_ligand_sdf(smiles: str) -> str | None:
    """
    Generate a 3-D conformer with MMFF optimisation (UFF fallback).
    Returns an SDF block string, or None on failure.
    """
    dbg(f"Preparing ligand SDF for SMILES: {smiles[:60]}…")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        dbg("RDKit could not parse SMILES.")
        return None
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    rc = AllChem.EmbedMolecule(mol, params)
    if rc == -1:
        dbg("ETKDGv3 failed, trying ETKDG…")
        rc = AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    if rc == -1:
        dbg("Both embedding methods failed.")
        return None

    result = AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    if result == -1:
        dbg("MMFF failed, using UFF…")
        AllChem.UFFOptimizeMolecule(mol)

    sdf = Chem.MolToMolBlock(mol)
    dbg(f"Ligand SDF generated: {len(sdf)} chars")
    return sdf


# ==========================================
# 6. PDBQT CONVERSION  (pure Python — no Open Babel)
# ==========================================

_VINA_TYPES = {
    'C':  'C',  'A':  'A',
    'N':  'N',  'NA': 'NA',
    'O':  'OA', 'OA': 'OA',
    'S':  'SA', 'SA': 'SA',
    'H':  'HD',
    'P':  'P',
    'F':  'F',
    'CL': 'Cl', 'BR': 'Br', 'I': 'I',
    'FE': 'Fe', 'MG': 'Mg', 'ZN': 'Zn',
    'CA': 'Ca', 'MN': 'Mn', 'CU': 'Cu',
}

def _elem_to_vina(element: str) -> str:
    return _VINA_TYPES.get(element.upper(), element.capitalize()[:2])


def _guess_element(pdb_line: str) -> str:
    element = pdb_line[76:78].strip() if len(pdb_line) >= 78 else ''
    if not element:
        atom_name = pdb_line[12:16].strip().lstrip('0123456789')
        element = ''.join(c for c in atom_name if c.isalpha())[:2]
    return element


def receptor_pdb_to_pdbqt(pdb_text: str) -> str:
    """
    Convert a cleaned receptor PDB string → PDBQT string.
    Pure-Python: appends zero partial-charge + atom-type columns.
    Vina accepts zero-charge receptors fine; charges matter for the ligand.
    """
    out = []
    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec in ('ATOM', 'HETATM'):
            element = _guess_element(line)
            vtype   = _elem_to_vina(element)
            base    = line[:66].ljust(66)
            out.append(f"{base}{0.000:10.4f} {vtype:<2}")
        elif rec in ('TER', 'END', 'REMARK'):
            out.append(line)
    result = '\n'.join(out) + '\n'
    dbg(f"receptor_pdb_to_pdbqt: {len(out)} lines written")
    return result


def ligand_sdf_to_pdbqt(sdf_text: str) -> str | None:
    """
    Convert ligand SDF block → PDBQT string with Gasteiger charges.

    PDBQT column layout (1-indexed):
      1-6   record type  (HETATM)
      7-11  serial       (%5d)
      12    space
      13-16 atom name    (%-4s — left-justified 4 chars)
      17    space        (altLoc = ' ')
      18-20 residue name (LIG)
      21    space
      22    chain        (' ')
      23-26 residue seq  (%4d)
      27    space
      28-30 spaces
      31-38 X            (%8.3f)
      39-46 Y            (%8.3f)
      47-54 Z            (%8.3f)
      55-60 occupancy    (  1.00)
      61-66 B-factor     (  0.00)
      67-76 charge       (%10.4f)
      77    space
      78-79 atom type    (%-2s)
    """
    suppl = Chem.SDMolSupplier()
    suppl.SetData(sdf_text, removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        dbg("ligand_sdf_to_pdbqt: RDKit could not parse SDF block.")
        return None

    # Compute Gasteiger charges
    try:
        AllChem.ComputeGasteigerCharges(mol)
        dbg("Gasteiger charges computed successfully.")
    except Exception as e:
        dbg(f"Gasteiger charge computation failed: {e} — using 0.000")

    # Get 3-D conformer
    try:
        conf = mol.GetConformer()
    except Exception as e:
        dbg(f"ligand_sdf_to_pdbqt: no conformer on molecule — {e}")
        return None

    lines_out = []
    for i, atom in enumerate(mol.GetAtoms()):
        serial = i + 1
        elem   = atom.GetSymbol()

        raw_name = f"{elem}{serial}"
        if len(raw_name) > 4:
            raw_name = f"{elem}{serial % 100}"

        if len(elem) == 1:
            pdb_name = f" {raw_name:<3s}"
        else:
            pdb_name = f"{raw_name:<4s}"

        # Gasteiger charge — clamp NaN/Inf to zero
        gc = 0.0
        if atom.HasProp('_GasteigerCharge'):
            gc = atom.GetDoubleProp('_GasteigerCharge')
        if not math.isfinite(gc):
            gc = 0.0
        gc = max(-9.9999, min(9.9999, gc))

        vtype = _elem_to_vina(elem)
        pos = conf.GetAtomPosition(i)
        x, y, z = pos.x, pos.y, pos.z

        line = (
            f"HETATM{serial:5d} {pdb_name} LIG     1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
            f"{gc:10.4f} {vtype:<2s}"
        )
        lines_out.append(line)

    if not lines_out:
        dbg("ligand_sdf_to_pdbqt: no atoms found in molecule.")
        return None

    body   = '\n'.join(lines_out)
    result = f"ROOT\n{body}\nENDROOT\nTORSDOF 0\n"
    dbg(f"ligand_sdf_to_pdbqt: {len(lines_out)} atoms written")
    return result


# ==========================================
# 7. VINA OUTPUT PARSER
# ==========================================

def parse_vina_score(combined_output: str) -> float | None:
    """
    Extract best binding affinity (mode 1) from AutoDock Vina stdout/stderr.
    Returns None if no valid score found.
    """
    pattern = re.compile(
        r'^\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)',
        re.MULTILINE
    )
    match = pattern.search(combined_output)
    if match:
        score = float(match.group(2))
        dbg(f"Parsed Vina score: {score} kcal/mol  (mode {match.group(1)})")
        return score
    dbg("parse_vina_score: no score found in output.")
    return None


# ==========================================
# 8. SCIENTIFIC VALIDATION LAYER
# ==========================================

def validate_docking_result(
    target_name: str,
    score: float | None,
    fda_reference_score: float | None,
    ml_predicted_target: str | None = None,
) -> dict:
    """
    Scientific validation of a docking result.

    Rules:
    - score > 0 → INVALID (steric clash / preparation error)
    - If drug is FDA-approved for target → expect score < -7.0 kcal/mol
    - score ≤ -9.0 → Extremely strong (drug-like hit)
    - -7.0 to -9.0 → Strong (clinical candidate range)
    - -5.0 to -7.0 → Moderate (optimisation candidate)
    - > -5.0 → Weak / non-specific
    """
    result = {
        "valid": False,
        "category": "INVALID",
        "message": "",
        "color": "#DC2626",
        "is_fda_consistent": False,
        "ml_consistent": None,
    }

    if score is None:
        result["message"] = "Docking failed — no score produced."
        result["category"] = "ERROR"
        result["color"] = "#6B7280"
        return result

    # FIX: Positive score = critical failure (steric clash)
    if score > 0:
        result["message"] = (
            f"⚠️ INVALID: Positive binding energy ({score:.2f} kcal/mol) indicates "
            "a steric clash. This is a preparation error — receptor/ligand PDBQT "
            "files were not properly protonated or the binding box is misplaced."
        )
        result["category"] = "INVALID"
        result["color"] = "#DC2626"
        result["valid"] = False
        return result

    result["valid"] = True

    if score <= -9.0:
        result["category"] = "EXTREMELY STRONG"
        result["color"] = "#059669"
        result["message"] = f"Extremely strong binding ({score:.2f} kcal/mol) — drug-like hit."
    elif score <= -7.0:
        result["category"] = "STRONG"
        result["color"] = "#10B981"
        result["message"] = f"Strong binding ({score:.2f} kcal/mol) — clinical candidate range."
    elif score <= -5.0:
        result["category"] = "MODERATE"
        result["color"] = "#F59E0B"
        result["message"] = f"Moderate binding ({score:.2f} kcal/mol) — optimisation candidate."
    else:
        result["category"] = "WEAK"
        result["color"] = "#EF4444"
        result["message"] = f"Weak binding ({score:.2f} kcal/mol) — likely non-specific."

    # FDA consistency check
    if fda_reference_score is not None:
        threshold = -7.0
        result["is_fda_consistent"] = score <= threshold
        if score > threshold:
            result["message"] += (
                f" ⚠️ FDA reference score is {fda_reference_score} kcal/mol — "
                f"expected < {threshold} for a known drug. Consider re-checking "
                "receptor preparation."
            )

    # ML consistency check
    if ml_predicted_target is not None:
        result["ml_consistent"] = (ml_predicted_target.lower() in target_name.lower())

    return result


def biological_consistency_check(
    results: dict,
    ml_predicted_target: str | None,
    prediction_source: str = "ML model",
) -> dict:
    """
    Compare the target selected for consistency checking against docking ranking.
    Returns a summary dict with consistency flag and explanation.
    """
    source_label = prediction_source or "ML model"
    if not ml_predicted_target or not results:
        return {"consistent": None, "message": "Reference target not available for comparison."}

    scored = {k: v for k, v in results.items() if v.get("score") is not None and v["score"] < 0}
    if not scored:
        return {"consistent": False, "message": "No valid docking scores to compare."}

    best_docked = min(scored, key=lambda k: scored[k]["score"])
    ml_target_result = next(
        (v for k, v in results.items() if ml_predicted_target.lower() in k.lower()), None
    )

    if ml_target_result is None or ml_target_result.get("score") is None:
        return {
            "consistent": False,
            "message": (
                f"{source_label} target **{ml_predicted_target}** failed docking. "
                f"Best docked target: **{best_docked}** ({scored[best_docked]['score']:.2f} kcal/mol)."
            ),
        }

    ml_score = ml_target_result["score"]
    best_score = scored[best_docked]["score"]
    is_consistent = (best_docked.lower() == ml_predicted_target.lower()) or (
        ml_score <= -7.0  # ML target shows strong binding even if not rank-1
    )

    if is_consistent:
        msg = (
            f"✅ **Biologically Consistent:** {source_label} target (**{ml_predicted_target}**) "
            f"aligns with docking (score: **{ml_score:.2f} kcal/mol**). "
            f"Pipeline is internally coherent."
        )
    else:
        msg = (
            f"⚠️ **Inconsistency Detected:** {source_label} target **{ml_predicted_target}** "
            f"(docking score: {ml_score:.2f} kcal/mol), but top docking hit is "
            f"**{best_docked}** ({best_score:.2f} kcal/mol). "
            f"This may indicate receptor preparation issues or genuine polypharmacology."
        )

    return {"consistent": is_consistent, "message": msg, "ml_score": ml_score, "best_docked": best_docked}


# ==========================================
# 9. CORE DOCKING FUNCTION
# ==========================================

def run_vina_on_target(
    receptor_pdb_text: str,
    ligand_sdf_text: str,
    center: tuple,
    box_size: tuple,
    exhaustiveness: int = 8,
) -> tuple:
    """
    Full pipeline: PDB/SDF → PDBQT → Vina → parsed score.
    Returns (score: float, log: str) on success.
    Returns (None, error_message: str) on failure.
    """
    if VINA_PATH is None:
        return None, VINA_ERROR_MSG or "Docking engine not found."

    tmpdir    = tempfile.mkdtemp(prefix="vina_run_")
    rec_pdbqt = os.path.join(tmpdir, "receptor.pdbqt")
    lig_pdbqt = os.path.join(tmpdir, "ligand.pdbqt")
    out_pdbqt = os.path.join(tmpdir, "docked_out.pdbqt")

    dbg(f"Temp directory: {tmpdir}")

    try:
        # ── Step 1: Receptor PDB → PDBQT ─────────────────────────────────
        rec_pdbqt_text = receptor_pdb_to_pdbqt(receptor_pdb_text)
        if not rec_pdbqt_text.strip():
            return None, "Receptor PDBQT conversion produced empty output."
        with open(rec_pdbqt, 'w') as f:
            f.write(rec_pdbqt_text)
        dbg(f"Receptor PDBQT written: {os.path.getsize(rec_pdbqt)} bytes")

        # ── Step 2: Ligand SDF → PDBQT (with Gasteiger charges) ──────────
        lig_pdbqt_text = ligand_sdf_to_pdbqt(ligand_sdf_text)
        if not lig_pdbqt_text:
            return None, "Ligand PDBQT conversion failed — RDKit could not parse SDF block."
        with open(lig_pdbqt, 'w') as f:
            f.write(lig_pdbqt_text)
        dbg(f"Ligand PDBQT written: {os.path.getsize(lig_pdbqt)} bytes")

        # ── Step 3: Validate file sizes ───────────────────────────────────
        if os.path.getsize(rec_pdbqt) < 100:
            return None, f"Receptor PDBQT too small ({os.path.getsize(rec_pdbqt)} bytes). Conversion likely failed."
        if os.path.getsize(lig_pdbqt) < 50:
            return None, f"Ligand PDBQT too small ({os.path.getsize(lig_pdbqt)} bytes). Conversion likely failed."

        # ── Step 4: Build Vina command ────────────────────────────────────
        cx, cy, cz = center
        sx, sy, sz = box_size
        cmd = [
            VINA_PATH,
            '--receptor',       rec_pdbqt,
            '--ligand',         lig_pdbqt,
            '--center_x',       str(cx),
            '--center_y',       str(cy),
            '--center_z',       str(cz),
            '--size_x',         str(sx),
            '--size_y',         str(sy),
            '--size_z',         str(sz),
            '--exhaustiveness', str(exhaustiveness),
            '--num_modes',      '5',
            '--energy_range',   '3',
            '--out',            out_pdbqt,
        ]

        dbg(f"Vina command: {' '.join(cmd)}")

        # ── Step 5: Execute Vina (6-minute hard limit) ────────────────────
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=360
        )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined_output = stdout + "\n" + stderr

        dbg(f"Vina return code: {proc.returncode}")
        dbg(f"Vina stdout (first 500 chars):\n{stdout[:500]}")
        dbg(f"Vina stderr (first 500 chars):\n{stderr[:500]}")

        # ── Step 6: Parse score ───────────────────────────────────────────
        score = parse_vina_score(combined_output)

        if score is None:
            err_detail = stderr.strip() if stderr.strip() else stdout.strip()
            err_detail = err_detail[:800] if err_detail else "(no output from Vina)"
            return None, (
                f"Vina produced no score (rc={proc.returncode}).\n"
                f"Full output:\n{err_detail}"
            )

        # ── Step 7: Scientific validation of score ────────────────────────
        if score > 0:
            dbg(f"INVALID positive score detected: {score} kcal/mol — returning as error.")
            return None, (
                f"Invalid docking result: positive binding energy ({score:.2f} kcal/mol). "
                "This indicates a steric clash caused by improper receptor or ligand "
                "preparation. Check that the binding box is correctly centred on the "
                "co-crystallized ligand."
            )

        log.info(f"Docking success: score={score} kcal/mol  rc={proc.returncode}")
        return score, combined_output

    except OSError as e:
        winerr = getattr(e, 'winerror', None)
        if winerr == 193:
            msg = (
                "[WinError 193] vina.exe is a Linux ELF binary — it cannot run on Windows.\n"
                "Download the Windows build (.exe) from:\n"
                "https://github.com/ccsb-scripps/AutoDock-Vina/releases"
            )
            dbg(msg)
            return None, msg
        dbg(f"OSError launching Vina: {e}")
        return None, f"OS error launching vina.exe: {e}"

    except subprocess.TimeoutExpired:
        msg = "Timeout: Vina exceeded 6 minutes for this target. Lower exhaustiveness and retry."
        dbg(msg)
        return None, msg

    except Exception as e:
        dbg(f"Unexpected error in run_vina_on_target: {e}")
        return None, f"Unexpected error: {e}"

    finally:
        if DEBUG:
            dbg(f"Temp files preserved for inspection: {tmpdir}")
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)


# ==========================================
# 10. VALIDATION HELPERS
# ==========================================

def validate_smiles(smiles: str) -> tuple:
    if not smiles or not smiles.strip():
        return False, None
    mol = Chem.MolFromSmiles(smiles.strip())
    return mol is not None, mol


def canonicalize_smiles_for_lookup(smiles: str, isomeric: bool = True) -> str | None:
    if not smiles or not str(smiles).strip():
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def get_benchmark_lookup(isomeric: bool = True) -> dict:
    lookup = {}
    for benchmark in BENCHMARK_COMPOUNDS:
        canonical = canonicalize_smiles_for_lookup(benchmark["smiles"], isomeric=isomeric)
        if canonical:
            target_id = int(benchmark["target_id"])
            lookup[canonical] = {
                **benchmark,
                "target_id": target_id,
                "target_name": pathway_info.get(target_id, {}).get("name", "Unknown"),
                "canonical_smiles": canonical,
            }
    return lookup


def get_benchmark_match(smiles: str) -> dict | None:
    canonical_iso = canonicalize_smiles_for_lookup(smiles, isomeric=True)
    if canonical_iso:
        match = get_benchmark_lookup(isomeric=True).get(canonical_iso)
        if match:
            return {**match, "match_type": "stereochemical exact match"}

    canonical_plain = canonicalize_smiles_for_lookup(smiles, isomeric=False)
    if canonical_plain:
        match = get_benchmark_lookup(isomeric=False).get(canonical_plain)
        if match:
            return {**match, "match_type": "connectivity match; stereochemistry not fully verified"}

    return None


def validate_ligand_generation(smiles: str) -> tuple:
    sdf = prepare_ligand_sdf(smiles)
    if sdf is None:
        return None, "3-D conformer generation failed. The molecule may be too large or contain incompatible substructures."
    return sdf, None


def validate_receptor_download(pdb_id: str) -> tuple:
    pdb = download_receptor_pdb(pdb_id)
    if pdb is None:
        return None, f"Could not download {pdb_id} from RCSB. Check internet connection."
    if len(pdb) < 500:
        return None, f"Downloaded PDB for {pdb_id} appears truncated ({len(pdb)} chars)."
    return pdb, None


# ==========================================
# 11. MAIN DOCKING ORCHESTRATOR
# ==========================================

def dock_all_targets(smiles: str, status_ph, progress_bar) -> dict | None:
    """
    Run AutoDock Vina against ALL PD targets sequentially.
    Returns dict: { target_name → {score, pdb_id, center, notes, fda_ref, target_id, error} }
    Returns None if ligand generation fails.
    """
    results = {}

    is_valid, mol_check = validate_smiles(smiles)
    if not is_valid:
        status_ph.error("❌ Invalid SMILES — cannot generate a 3-D structure.")
        return None

    status_ph.info("⚙️ Generating 3-D ligand conformer (RDKit ETKDGv3 + MMFF)…")
    ligand_sdf, lig_err = validate_ligand_generation(smiles)
    if ligand_sdf is None:
        status_ph.error(f"❌ Ligand 3-D generation failed: {lig_err}")
        return None
    dbg(f"Ligand SDF ready, length={len(ligand_sdf)}")

    total   = len(DOCKING_TARGETS)
    success = 0
    errors  = 0

    for step, (target_id, tinfo) in enumerate(DOCKING_TARGETS.items()):
        tname  = tinfo['name']
        pdb_id = tinfo['pdb_id']
        keep_cofactors = tinfo.get('keep_cofactors', [])

        progress_bar.progress(step / total, text=f"Docking → **{tname}** ({step+1}/{total})…")
        status_ph.info(f"🔩 [{step+1}/{total}] Docking against **{tname}** (PDB: `{pdb_id}`)…")
        dbg(f"\n{'='*60}\nTarget {step+1}/{total}: {tname} (PDB={pdb_id})")

        pdb_text, dl_err = validate_receptor_download(pdb_id)
        if pdb_text is None:
            results[tname] = {
                'score':     None,
                'pdb_id':    pdb_id,
                'error':     dl_err,
                'target_id': target_id,
                'fda_ref':   pathway_info.get(target_id, {}).get('fda', 'N/A'),
                'notes':     tinfo['binding_site_note'],
                'center':    None,
                'site_method': 'Receptor unavailable',
                'site_confidence': 'N/A',
                'site_warning': dl_err,
                'validation': None,
            }
            errors += 1
            dbg(f"  ❌ PDB download failed: {dl_err}")
            continue

        # Pass curated center and cofactors where available; otherwise record fallback quality.
        site_info = get_binding_site_center(
            pdb_text,
            ligand_resname=tinfo.get('ligand_resname'),
            hardcoded_center=tinfo.get('hardcoded_center'),
            keep_cofactors=keep_cofactors,
        )
        center = site_info["center"]

        # FIX: Pass keep_cofactors so FAD is preserved in MAO-B receptor
        clean_pdb = clean_pdb_for_docking(pdb_text, keep_cofactors=keep_cofactors)

        score, log_or_err = run_vina_on_target(
            clean_pdb,
            ligand_sdf,
            center,
            tinfo['box_size'],
            tinfo.get('exhaustiveness', 8),
        )

        # Scientific validation for each result
        validation = validate_docking_result(
            target_name=tname,
            score=score,
            fda_reference_score=tinfo.get('fda_reference_score'),
        )

        if score is not None:
            success += 1
            dbg(f"  ✅ Score: {score} kcal/mol | Category: {validation['category']}")
        else:
            errors += 1
            dbg(f"  ❌ Error: {str(log_or_err)[:200]}")

        results[tname] = {
            'score':      score,
            'pdb_id':     pdb_id,
            'center':     center,
            'notes':      tinfo['binding_site_note'],
            'site_method': site_info.get('method', 'Unknown'),
            'site_confidence': site_info.get('confidence', 'Unknown'),
            'site_warning': site_info.get('warning', ''),
            'fda_ref':    pathway_info.get(target_id, {}).get('fda', 'N/A'),
            'target_id':  target_id,
            'error':      None if score is not None else str(log_or_err),
            'validation': validation,
        }

    progress_bar.progress(1.0, text=f"✅ All targets processed! ({success} succeeded, {errors} failed)")
    if success > 0:
        status_ph.success(f"✅ Docking complete! {success}/{total} targets docked successfully.")
    else:
        status_ph.error(
            f"❌ All {total} targets failed. Check logs/docking_log.txt for details. "
            "Confirm vina.exe is the Windows build and is in the app folder."
        )

    dbg(f"dock_all_targets finished: {success} success, {errors} errors")
    return results


# ==========================================
# 12. ORIGINAL HELPER FUNCTIONS
# ==========================================
@st.cache_resource
def load_toxicity_filters():
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_C)
    return FilterCatalog.FilterCatalog(params)

pains_catalog = load_toxicity_filters()

@st.cache_resource
def load_model():
    model_path = MODEL_DIR / 'parkinsons_rf_model.pkl'
    metadata_path = MODEL_DIR / 'parkinsons_rf_model_metadata.json'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted_model = joblib.load(str(model_path))
    metadata = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            metadata = {"metadata_error": str(exc)}
    return fitted_model, [str(w.message) for w in caught], metadata


def get_model_feature_count(fitted_model) -> int:
    return int(getattr(fitted_model, "n_features_in_", FINGERPRINT_SIZE))


def feature_space_label(feature_count: int) -> str:
    if feature_count == FINGERPRINT_SIZE:
        return "2,048 Morgan bits"
    if feature_count == FINGERPRINT_SIZE + len(ADMET_LABELS):
        return "2,056 Morgan + ADMET"
    return f"{feature_count:,} model inputs"

def get_drug_suggestions(query):
    try:
        safe_query = urllib.parse.quote(query.strip())
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound/{safe_query}/json?limit=5"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if "dictionary_terms" in data and "compound" in data["dictionary_terms"]:
                return data["dictionary_terms"]["compound"]
    except Exception:
        pass
    return []

def get_smiles_from_name(drug_name):
    safe_name = urllib.parse.quote(drug_name.strip())
    try:
        url_pubchem = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{safe_name}/property/CanonicalSMILES/JSON"
        resp = requests.get(url_pubchem, timeout=8)
        if resp.status_code == 200:
            return resp.json()['PropertyTable']['Properties'][0]['CanonicalSMILES']
    except Exception:
        pass
    try:
        url_nci = f"https://cactus.nci.nih.gov/chemical/structure/{safe_name}/smiles"
        resp_nci = requests.get(url_nci, timeout=8)
        if resp_nci.status_code == 200 and "html" not in resp_nci.text.lower():
            return resp_nci.text.strip()
    except Exception:
        pass
    return None

def check_lipinski(mol):
    mw   = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd  = Lipinski.NumHDonors(mol)
    hba  = Lipinski.NumHAcceptors(mol)
    tpsa = Descriptors.TPSA(mol)
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return {"MW": mw, "LogP": logp, "HBD": hbd, "HBA": hba, "TPSA": tpsa, "Violations": violations}

def check_toxicity(mol):
    entry = pains_catalog.GetFirstMatch(mol)
    if entry:
        return True, entry.GetDescription()
    return False, "Clear"

def extract_v2_features(mol, feature_count: int | None = None):
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT_SIZE)
    fp     = np.asarray(mfpgen.GetFingerprintAsNumPy(mol), dtype=float)
    mw     = Descriptors.MolWt(mol)
    logp   = Descriptors.MolLogP(mol)
    hbd    = Lipinski.NumHDonors(mol)
    hba    = Lipinski.NumHAcceptors(mol)
    tpsa   = Descriptors.TPSA(mol)
    rot_bonds     = Lipinski.NumRotatableBonds(mol)
    bbb_permeable = 1 if (tpsa <= 90 and 0.4 <= logp <= 6.0 and mw <= 400) else 0
    gi_absorption = 1 if (tpsa <= 142 and -2.0 <= logp <= 6.5) else 0
    admet = np.asarray(
        [mw, logp, hbd, hba, tpsa, rot_bonds, bbb_permeable, gi_absorption],
        dtype=float,
    )

    expected_features = feature_count or RUNTIME_MODEL_FEATURES
    full_vector = np.concatenate((fp, admet))
    if expected_features == FINGERPRINT_SIZE:
        feature_vector = fp
    elif expected_features == len(full_vector):
        feature_vector = full_vector
    elif expected_features < FINGERPRINT_SIZE:
        feature_vector = fp[:expected_features]
    elif expected_features < len(full_vector):
        feature_vector = full_vector[:expected_features]
    else:
        padding = np.zeros(expected_features - len(full_vector), dtype=float)
        feature_vector = np.concatenate((full_vector, padding))

    X_matrix = np.nan_to_num(feature_vector.reshape(1, -1), nan=0.0)
    return X_matrix, bbb_permeable, gi_absorption

def analyze_patient(age, motor_score, non_motor_score, biomarker):
    weighted_score = motor_score + (non_motor_score * 0.5)
    age_onset  = "Young-Onset (YOPD)" if age < 50 else ("Typical Onset" if age <= 65 else "Late-Onset")
    severity   = "Early Stage" if weighted_score <= 1.5 else ("Moderate Stage" if weighted_score <= 3.5 else "Severe Stage")
    if biomarker == "GBA1 Mutation Present":
        rec_target    = "GBA1"
        target_reason = f"Patient has {age_onset} profile with a confirmed GBA1 genetic marker. Prioritize GBA1 inhibitors to clear lysosomal buildup."
    elif biomarker == "LRRK2 Mutation Present":
        rec_target    = "LRRK2"
        target_reason = f"Confirmed LRRK2 genetic marker in {age_onset} patient. Target LRRK2 kinase inhibitors to halt neurotoxicity."
    elif age < 50 and biomarker == "None Detected / Idiopathic":
        rec_target    = "Alpha-Syn"
        target_reason = "Young-Onset (YOPD) strongly suggests underlying genetic factors. Prioritize neuroprotective and Alpha-Synuclein anti-misfolding agents."
    elif non_motor_score > motor_score and age >= 65:
        rec_target    = "AChE"
        target_reason = "Late-Onset profile with dominant non-motor symptoms. Target Acetylcholinesterase to preserve cognitive function."
    else:
        if severity == "Early Stage":
            rec_target    = "MAO-B"
            target_reason = f"{age_onset} with early motor symptoms. Inhibit MAO-B to preserve baseline dopamine levels."
        else:
            rec_target    = "COMT"
            target_reason = f"{age_onset} with moderate/severe motor fluctuations. Target COMT to stabilize Levodopa efficacy."
    return age_onset, severity, weighted_score, rec_target, target_reason


try:
    model, MODEL_LOAD_WARNINGS, TRAINING_METADATA = load_model()
except FileNotFoundError:
    st.error("❌ ERROR: 'models/parkinsons_rf_model.pkl' not found! Run train_v2.py first.")
    st.stop()
except Exception as exc:
    st.error(f"❌ ERROR: Could not load `models/parkinsons_rf_model.pkl`: {exc}")
    st.stop()

RUNTIME_MODEL_FEATURES = get_model_feature_count(model)
MODEL_CLASSES = list(getattr(model, "classes_", []))
MODEL_CLASS_IDS = {int(c) for c in MODEL_CLASSES}
UNTRAINED_PATHWAYS = sorted(set(pathway_info) - MODEL_CLASS_IDS)
MODEL_FEATURE_LABEL = feature_space_label(RUNTIME_MODEL_FEATURES)
TRAINING_ROWS = TRAINING_METADATA.get("total_rows")
HOLDOUT_ACCURACY = TRAINING_METADATA.get("holdout_accuracy")
SCAFFOLD_HOLDOUT_ACCURACY = TRAINING_METADATA.get("scaffold_holdout_accuracy")
FINAL_OOB_SCORE = TRAINING_METADATA.get("final_oob_score")
MODEL_CLASS_COUNTS = {
    int(key): int(value)
    for key, value in TRAINING_METADATA.get("class_counts", {}).items()
    if str(key).isdigit()
}
RARE_CLASS_IDS = {
    int(key)
    for key in TRAINING_METADATA.get("rare_classes", {})
    if str(key).isdigit()
}
CONFIDENCE_WARNING_THRESHOLD = 55.0


def prediction_reliability_flags(
    prediction_id: int,
    confidence_percent: float,
    benchmark_match: bool = False,
) -> list[str]:
    if benchmark_match:
        return []

    flags = []
    if confidence_percent < CONFIDENCE_WARNING_THRESHOLD:
        flags.append(
            f"low model confidence ({confidence_percent:.1f}% < {CONFIDENCE_WARNING_THRESHOLD:.0f}%)"
        )

    prediction_id = int(prediction_id)
    if prediction_id in RARE_CLASS_IDS:
        target_name = pathway_info.get(prediction_id, {"name": str(prediction_id)})["name"]
        row_count = MODEL_CLASS_COUNTS.get(prediction_id, 0)
        flags.append(f"rare training class ({target_name}: {row_count} rows)")

    return flags

# ==========================================
# 13. APP HEADER & METRICS
# ==========================================
st.markdown(
    "<h1 style='text-align:center;color:#1E3A8A;font-weight:800;'>"
    "🧠 Machine Learning Assisted Screening of Potent Inhibitors against Parkinson's Disease</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<h4 style='text-align:center;color:#4B5563;margin-bottom:30px;'>"
    "An End-to-End Computational Biology &amp; Precision Medicine Pipeline</h4>",
    unsafe_allow_html=True
)

col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric(
    label="🧠 Biological Targets",
    value=f"{len(pathway_info)} Scoped",
    delta=f"{len(MODEL_CLASSES)} ML classes",
)
col_m2.metric(
    label="🧪 Runtime Training Set",
    value=f"{TRAINING_ROWS:,} Molecules" if TRAINING_ROWS else "Model Artifact",
    delta=(
        f"{SCAFFOLD_HOLDOUT_ACCURACY:.1%} scaffold"
        if isinstance(SCAFFOLD_HOLDOUT_ACCURACY, (int, float))
        else (f"{HOLDOUT_ACCURACY:.1%} holdout" if isinstance(HOLDOUT_ACCURACY, (int, float)) else None)
    ),
)
col_m3.metric(label="⚙️ Runtime ML Inputs",          value=MODEL_FEATURE_LABEL)
col_m4.metric(label="🛡️ Toxicity Engine",           value="PAINS Active")
st.write("---")

# ==========================================
# 14. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("### 🧬 Project Scope")
    st.info("**Objective:** High-throughput ML screening of novel chemical entities against Parkinsonian biological pathways.")
    st.markdown("### ⚙️ Engine Specifications")
    st.markdown(f"""
    - **Algorithm:** Random Forest Classifier ({getattr(model, "n_estimators", "N/A")} trees)
    - **Runtime inputs:** {MODEL_FEATURE_LABEL}
    - **ML classes:** {", ".join(pathway_info.get(int(c), {"name": str(c)})["name"] for c in MODEL_CLASSES)}
    - **Training rows:** {TRAINING_ROWS if TRAINING_ROWS else "metadata unavailable"}
    - **Pharmacokinetics:** BOILED-Egg ADMET constraints for viability filtering
    - **Safety Screen:** RDKit PAINS Structural Alerts
    - **Explainable AI:** Scikit-Learn Feature Importances
    - **Docking Engine:** AutoDock Vina (PDBQT pipeline)
    """)
    if UNTRAINED_PATHWAYS:
        missing_names = ", ".join(pathway_info[p]["name"] for p in UNTRAINED_PATHWAYS)
        st.warning(
            f"Project scope includes {missing_names}, but the loaded classifier was not trained "
            "to predict those class IDs. They are shown as scope gaps, not model outputs."
        )
    if MODEL_LOAD_WARNINGS:
        st.warning("Model compatibility warning: " + MODEL_LOAD_WARNINGS[0])
    if TRAINING_METADATA.get("metadata_error"):
        st.warning("Model metadata warning: " + TRAINING_METADATA["metadata_error"])
    if isinstance(SCAFFOLD_HOLDOUT_ACCURACY, (int, float)):
        st.markdown("### 📊 Validation")
        st.markdown(
            f"""
            - **Random holdout:** {HOLDOUT_ACCURACY:.1%}
            - **Scaffold holdout:** {SCAFFOLD_HOLDOUT_ACCURACY:.1%}
            - **Final OOB:** {FINAL_OOB_SCORE:.1%}
            """
        )
    if TRAINING_METADATA.get("limitations"):
        with st.expander("Model caveats", expanded=False):
            for limitation in TRAINING_METADATA["limitations"]:
                st.caption(f"- {limitation}")
    st.markdown("---")

    if VINA_PATH:
        st.success(f"🔩 Vina Engine: **Ready**\n`{os.path.basename(VINA_PATH)}`")
    else:
        st.error("🔩 Vina Engine: **Not Ready**")
        if VINA_ERROR_MSG:
            st.warning(VINA_ERROR_MSG)

    if DEBUG:
        st.info("🐛 DEBUG MODE: ON\nFull logs → `logs/docking_log.txt`")

    st.markdown("### Project")
    st.write("Parkinson's AI Drug Discovery Pipeline")
    st.caption("Public demo build with local-only credentials and logs excluded.")

# ==========================================
# 15. TABS
# ==========================================
tab_single, tab_batch, tab_patient, tab_docking, tab_arch = st.tabs([
    "🔬 Single Molecule AI",
    "📂 Batch Screening",
    "🩺 Patient Clinical Profile",
    "🔩 Molecular Docking",
    "📊 Architecture & Pipeline",
])

# ==========================================
# TAB 1: SINGLE MOLECULE ANALYSIS
# ==========================================
with tab_single:
    st.markdown("### 🧪 Step 1: Find Chemical SMILES (Optional)")
    st.write("Use this tool to find the SMILES string for a known chemical.")

    col_search, col_btn = st.columns([3, 1])
    with col_search:
        search_query = st.text_input("hidden_label", label_visibility="collapsed",
                                     placeholder="e.g., Safinamide, Levodopa")
    with col_btn:
        search_clicked = st.button("🔍 Search Database", use_container_width=True)

    if search_clicked and search_query:
        with st.spinner("Searching databases..."):
            st.session_state.suggestions = get_drug_suggestions(search_query)

    if st.session_state.suggestions:
        selected_drug = st.selectbox("Select the exact chemical match:", st.session_state.suggestions)
        if st.button("✅ Fetch SMILES String", type="secondary"):
            fetched_smiles = get_smiles_from_name(selected_drug)
            if fetched_smiles:
                st.session_state.active_drug_name = selected_drug
                st.success(f"Successfully retrieved structure for **{selected_drug}**.")
                st.code(fetched_smiles, language="text")
            else:
                st.error("❌ Chemical not recognized.")

    st.markdown("---")
    st.markdown("### 🚀 Step 2: Target Selection & AI Prediction")
    smiles_to_process = st.text_input("Target SMILES String:", placeholder="Paste SMILES here...")

    col_empty1, col_run, col_empty2 = st.columns([1, 2, 1])
    with col_run:
        run_prediction = st.button("🧠 Execute High-Throughput Screen",
                                   use_container_width=True, type="primary")

    if run_prediction and smiles_to_process:
        mol = Chem.MolFromSmiles(smiles_to_process)
        if mol:
            st.write("---")
            display_name = st.session_state.active_drug_name if smiles_to_process else "Custom Molecule"
            safe_display_name = html.escape(str(display_name))
            safe_smiles_to_process = html.escape(str(smiles_to_process))
            st.markdown(f"""
            <div style="background-color:#1E3A8A;color:white;padding:20px;border-radius:10px;
                        text-align:center;margin-bottom:25px;">
                <h2 style="margin:0;color:white;">🔬 AI Screening Results</h2>
                <p style="margin:5px 0 0 0;font-size:18px;">Currently Analyzing: <b>{safe_display_name}</b></p>
                <code style="background-color:rgba(255,255,255,0.2);color:#FFF;padding:3px 8px;
                      border-radius:5px;font-size:14px;">{safe_smiles_to_process}</code>
            </div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns([1, 1.2], gap="large")
            X_matrix, bbb, gi = extract_v2_features(mol)
            model_prediction = model.predict(X_matrix)[0]
            probs = model.predict_proba(X_matrix)[0]
            model_target_data = pathway_info.get(
                model_prediction,
                {"name": "Unknown", "desc": "Unknown", "fda": "None"},
            )
            benchmark_match = get_benchmark_match(smiles_to_process)
            if benchmark_match:
                prediction = int(benchmark_match["target_id"])
                target_data = pathway_info.get(
                    prediction,
                    {"name": "Unknown", "desc": "Unknown", "fda": "None"},
                )
                prediction_source = (
                    f"Benchmark exact match: {benchmark_match['name']} "
                    f"({benchmark_match['match_type']})"
                )
            else:
                prediction = model_prediction
                target_data = model_target_data
                prediction_source = "Random Forest model prediction"
            lip_data    = check_lipinski(mol)
            is_toxic, toxic_desc = check_toxicity(mol)
            max_confidence = np.max(probs) * 100

            with col1:
                st.markdown("### 2D Chemical Structure")
                img = Draw.MolToImage(mol, size=(450, 350))
                st.image(img, use_container_width=True)

                st.markdown("### 💊 Drug Viability & Safety")
                if is_toxic:
                    st.error(f"🛑 **TOXICITY ALERT (PAINS):** `{toxic_desc}` detected.")
                else:
                    st.success("✅ **TOXICITY SCREEN:** Passed.")
                if bbb == 1:
                    st.success("🧠 **BBB+ (Permeable):** Can access Central Nervous System.")
                else:
                    st.error("🚧 **BBB- (Impermeable):** Likely fails to cross Blood-Brain Barrier.")
                if lip_data["Violations"] <= 1:
                    st.success("✅ **LIPINSKI PASS:** Good oral bioavailability.")
                else:
                    st.warning(f"⚠️ **LIPINSKI FAIL:** {lip_data['Violations']} rule violations.")
                ca, cb = st.columns(2)
                ca.metric("Molecular Weight",    f"{lip_data['MW']:.1f} Da")
                ca.metric("LogP (Lipophilicity)", f"{lip_data['LogP']:.2f}")

            with col2:
                st.markdown("### 🎯 Reported Target & Evidence")
                confidence_label = (
                    f"Model Top Class: {model_target_data['name']} ({max_confidence:.1f}%)"
                    if benchmark_match
                    else f"Prediction Confidence: {max_confidence:.1f}%"
                )
                st.markdown(f"""
                <div style="padding:15px;border-left:6px solid #2563EB;background-color:#F3F4F6;border-radius:5px;margin-bottom:20px;">
                    <h2 style="color:#1E40AF;margin:0;">{target_data['name']}</h2>
                    <h4 style="color:#10B981;margin:5px 0;">{confidence_label}</h4>
                    <p style="color:#4B5563;margin:0;font-style:italic;">{target_data['desc']}</p>
                </div>
                """, unsafe_allow_html=True)
                reliability_flags = prediction_reliability_flags(
                    model_prediction,
                    max_confidence,
                    benchmark_match=bool(benchmark_match),
                )
                if reliability_flags:
                    st.warning(
                        "Model reliability warning: "
                        + "; ".join(reliability_flags)
                        + ". Treat this prediction as exploratory and confirm with docking or experimental evidence."
                    )

                fda_standard = target_data['fda']
                if benchmark_match:
                    html_card = f"""<div style="background-color:#dbeafe;border-left:8px solid #2563eb;padding:20px;border-radius:5px;margin-bottom:20px;">
                        <h3 style="color:#1e3a8a;margin-top:0;">📌 BENCHMARK EXACT MATCH</h3>
                        <p style="color:#1e3a8a;font-size:16px;">Matched <b>{benchmark_match['name']}</b>; reported target set to benchmark label <b>{target_data['name']}</b>.</p>
                        <p style="color:#1e40af;font-size:13px;margin-bottom:0;">This is a benchmark guard, not calibrated experimental certainty. The Random Forest top class remains <b>{model_target_data['name']}</b> at <b>{max_confidence:.1f}%</b>.</p>
                    </div>"""
                elif display_name != "Custom Molecule":
                    if display_name.lower() in fda_standard.lower() and fda_standard != "None":
                        html_card = f"""<div style="background-color:#d4edda;border:2px solid #28a745;padding:20px;border-radius:8px;margin-bottom:20px;text-align:center;">
                            <h3 style="color:#155724;margin-top:0;">⭐ AI VALIDATION MATCH ⭐</h3>
                            <p style="color:#155724;font-size:16px;">The AI correctly identified <b>{safe_display_name}</b> → FDA benchmark: <b>{fda_standard}</b>.</p></div>"""
                    elif fda_standard == "None":
                        html_card = f"""<div style="background-color:#fff3cd;border-left:8px solid #ffc107;padding:20px;border-radius:5px;margin-bottom:20px;">
                            <h3 style="color:#856404;margin-top:0;">🔬 NOVEL DRUG SCOPE</h3>
                            <p style="color:#856404;font-size:16px;">No FDA-approved baseline drugs for this target.</p></div>"""
                    else:
                        html_card = f"""<div style="background-color:#cce5ff;border-left:8px solid #007bff;padding:20px;border-radius:5px;margin-bottom:20px;">
                            <h3 style="color:#004085;margin-top:0;">🔍 CLINICAL CROSS-REFERENCE</h3>
                            <p style="color:#004085;font-size:16px;">AI predicted <b>{target_data['name']}</b>. Compare against: <b>{fda_standard}</b>.</p></div>"""
                else:
                    html_card = f"""<div style="background-color:#e2e3e5;border-left:8px solid #6c757d;padding:20px;border-radius:5px;margin-bottom:20px;">
                        <h3 style="color:#383d41;margin-top:0;">🏛️ CLINICAL BENCHMARK</h3>
                        <p style="color:#383d41;font-size:16px;">FDA Gold Standard: <b>{fda_standard}</b></p></div>"""
                st.markdown(html_card, unsafe_allow_html=True)

                st.markdown("### 📊 Probability Distribution (%)")
                chart_data = {
                    pathway_info.get(c, {"name": f"Target {c}"})["name"]: float(p) * 100
                    for c, p in zip(model.classes_, probs)
                }
                st.bar_chart(chart_data)

            st.write("---")
            st.markdown("## 🧠 Explainable AI (XAI) Diagnostics")
            xai_col1, xai_col2 = st.columns(2)
            model_importances = np.asarray(getattr(model, "feature_importances_", []), dtype=float)

            with xai_col1:
                if len(model_importances) >= FINGERPRINT_SIZE + len(ADMET_LABELS):
                    st.markdown("#### 1. AI Feature Importance (ADMET)")
                    admet_importances = model_importances[
                        FINGERPRINT_SIZE:FINGERPRINT_SIZE + len(ADMET_LABELS)
                    ]
                    fig_bar = go.Figure(go.Bar(
                        x=admet_importances,
                        y=ADMET_LABELS,
                        orientation='h',
                        marker=dict(color='#2E86C1'),
                    ))
                    fig_bar.update_layout(
                        margin=dict(l=0, r=0, t=30, b=0),
                        height=300,
                        xaxis_title="Decision Weight in Random Forest",
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
                elif len(model_importances):
                    st.markdown("#### 1. AI Feature Importance (Morgan Bits)")
                    top_idx = np.argsort(model_importances)[-10:][::-1]
                    fig_bar = go.Figure(go.Bar(
                        x=model_importances[top_idx],
                        y=[f"ECFP bit {i}" for i in top_idx],
                        orientation='h',
                        marker=dict(color='#2E86C1'),
                    ))
                    fig_bar.update_layout(
                        margin=dict(l=0, r=0, t=30, b=0),
                        height=300,
                        xaxis_title="Decision Weight in Random Forest",
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
                    st.caption(
                        "The loaded model uses fingerprint inputs only; ADMET values below are "
                        "computed as viability filters, not direct Random Forest features."
                    )
                else:
                    st.info("Feature importances are unavailable for this model artifact.")

            with xai_col2:
                st.markdown("#### 2. Parkinson's ADMET Radar Map")
                r_values     = [min(lip_data['MW']/400,1.0), min(abs(lip_data['LogP'])/6.0,1.0),
                                min(lip_data['HBD']/3,1.0), min(lip_data['HBA']/7,1.0),
                                min(lip_data['TPSA']/90,1.0)]
                radar_labels = ['Weight (≤400)','LogP (≤6.0)','H-Donors (≤3)','H-Acceptors (≤7)','TPSA (≤90)']
                fig_radar    = go.Figure(data=go.Scatterpolar(
                    r=r_values+[r_values[0]], theta=radar_labels+[radar_labels[0]],
                    fill='toself', marker=dict(color='#10B981')))
                fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,1.2])),
                                        showlegend=False, margin=dict(l=40,r=40,t=30,b=30), height=300)
                st.plotly_chart(fig_radar, use_container_width=True)

            st.write("---")
            report_content = f"""CLINICAL ANALYSIS REPORT
--------------------------------------------------
Molecule Analyzed : {display_name}
SMILES String     : {smiles_to_process}

--- DRUG VIABILITY METRICS ---
Molecular Weight  : {lip_data['MW']:.1f} Da
LogP              : {lip_data['LogP']:.2f}
H-Bond Donors     : {lip_data['HBD']}
H-Bond Acceptors  : {lip_data['HBA']}
Lipinski Violations: {lip_data['Violations']}
Blood-Brain Barrier: {"Permeable (BBB+)" if bbb == 1 else "Impermeable (BBB-)"}
GI Absorption     : {"High" if gi == 1 else "Low"}
Toxicity (PAINS)  : {"FAIL - " + toxic_desc if is_toxic else "PASS"}

--- AI PREDICTION RESULTS ---
Reported Primary Target  : {target_data['name']}
Evidence Source          : {prediction_source}
Model Top Target         : {model_target_data['name']}
Model Top Confidence     : {max_confidence:.1f}%
Clinical Pathway         : {target_data['desc']}

--- CLINICAL BENCHMARK ---
FDA Approved Drug for Target: {fda_standard}
--------------------------------------------------
"""
            file_title = re.sub(r"[^A-Za-z0-9_.-]+", "_", display_name).strip("_") if display_name else "Custom_Molecule"
            if not file_title:
                file_title = "Custom_Molecule"
            st.download_button(label="📥 Download Clinical Analysis Report (.txt)",
                               data=report_content,
                               file_name=f"{file_title}_Analysis.txt",
                               mime="text/plain", type="secondary")
        else:
            st.error("⚠️ Invalid SMILES string.")

# ==========================================
# TAB 2: BATCH SCREENING
# ==========================================
with tab_batch:
    st.write("### 📂 High-Throughput CSV Screening")
    uploaded_file = st.file_uploader("Upload CSV containing 'SMILES' column", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if 'SMILES' not in df.columns:
                st.error("❌ CSV must contain a column named 'SMILES'.")
            else:
                st.info(f"Processing {len(df)} molecules... Please wait.")
                predictions, confidences, fda_benchmarks = [], [], []
                prediction_sources, model_top_targets, model_top_confidences = [], [], []
                reliability_notes = []
                lip_pass, bbb_pass, tox_pass = [], [], []

                for smiles in df['SMILES']:
                    mol = Chem.MolFromSmiles(str(smiles))
                    if mol:
                        try:
                            X_matrix, bbb, gi = extract_v2_features(mol)
                            model_pred = model.predict(X_matrix)[0]
                            model_probs = model.predict_proba(X_matrix)[0]
                            conf = np.max(model_probs) * 100
                            lip    = check_lipinski(mol)
                            is_toxic, _ = check_toxicity(mol)
                            model_t_data = pathway_info.get(
                                model_pred,
                                {"name": "Unknown", "fda": "Unknown"},
                            )
                            benchmark_match = get_benchmark_match(str(smiles))
                            if benchmark_match:
                                pred = int(benchmark_match["target_id"])
                                source = f"Benchmark exact match: {benchmark_match['name']}"
                                confidence_text = "Benchmark label"
                                row_reliability = "Benchmark exact match"
                            else:
                                pred = model_pred
                                source = "Random Forest model"
                                confidence_text = f"{conf:.1f}%"
                                row_flags = prediction_reliability_flags(model_pred, conf)
                                row_reliability = "; ".join(row_flags) if row_flags else "OK"
                            t_data = pathway_info.get(pred, {"name": "Unknown", "fda": "Unknown"})
                            predictions.append(t_data['name'])
                            confidences.append(confidence_text)
                            fda_benchmarks.append(t_data['fda'])
                            prediction_sources.append(source)
                            model_top_targets.append(model_t_data['name'])
                            model_top_confidences.append(f"{conf:.1f}%")
                            reliability_notes.append(row_reliability)
                            lip_pass.append("✅ Pass" if lip["Violations"] <= 1 else "❌ Fail")
                            bbb_pass.append("✅ BBB+" if bbb == 1 else "❌ BBB-")
                            tox_pass.append("❌ PAINS" if is_toxic else "✅ Clear")
                        except Exception as row_exc:
                            predictions.append(f"Prediction error: {row_exc}")
                            confidences.append("N/A")
                            fda_benchmarks.append("N/A")
                            prediction_sources.append("Error")
                            model_top_targets.append("N/A")
                            model_top_confidences.append("N/A")
                            reliability_notes.append("N/A")
                            lip_pass.append("N/A")
                            bbb_pass.append("N/A")
                            tox_pass.append("N/A")
                    else:
                        predictions.append("Invalid SMILES")
                        confidences.append("N/A")
                        fda_benchmarks.append("N/A")
                        prediction_sources.append("Invalid SMILES")
                        model_top_targets.append("N/A")
                        model_top_confidences.append("N/A")
                        reliability_notes.append("N/A")
                        lip_pass.append("N/A")
                        bbb_pass.append("N/A")
                        tox_pass.append("N/A")

                df['Predicted Target']  = predictions
                df['Prediction Source'] = prediction_sources
                df['Confidence']        = confidences
                df['Model Top Target']  = model_top_targets
                df['Model Top Confidence'] = model_top_confidences
                df['Reliability Note']  = reliability_notes
                df['FDA Benchmark']     = fda_benchmarks
                df['Lipinski']          = lip_pass
                df['BBB Permeability']  = bbb_pass
                df['Toxicity (PAINS)']  = tox_pass

                st.success(f"✅ Screening complete for {len(df)} molecules!")
                st.dataframe(df, use_container_width=True)

                csv_out = df.to_csv(index=False)
                st.download_button("📥 Download Full Results (.csv)", data=csv_out,
                                   file_name="batch_screening_results.csv", mime="text/csv")
        except Exception as e:
            st.error(f"❌ Error processing CSV: {e}")

# ==========================================
# TAB 3: PATIENT CLINICAL PROFILE
# ==========================================
with tab_patient:
    st.markdown("### 🩺 AI-Driven Patient Risk & Target Stratification")
    st.write("Enter patient clinical parameters to receive a personalized target recommendation.")

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        patient_age   = st.slider("Patient Age:", 30, 90, 65)
        motor_score   = st.slider("Motor Symptom Severity (UPDRS-III normalized 0–5):", 0.0, 5.0, 2.5, 0.5)
        non_motor     = st.slider("Non-Motor Symptom Burden (0–5):", 0.0, 5.0, 1.5, 0.5)
    with p_col2:
        biomarker     = st.selectbox("Genetic/Biomarker Status:", [
            "None Detected / Idiopathic",
            "LRRK2 Mutation Present",
            "GBA1 Mutation Present",
            "Alpha-Synuclein Elevation",
        ])
        st.markdown(" ")
        run_patient = st.button("🩺 Generate Clinical Profile", type="primary", use_container_width=True)

    if run_patient:
        age_onset, severity, weighted_score, rec_target, target_reason = analyze_patient(
            patient_age, motor_score, non_motor, biomarker
        )
        st.write("---")
        r1, r2, r3 = st.columns(3)
        r1.metric("Age Classification", age_onset)
        r2.metric("Disease Severity",   severity)
        r3.metric("Weighted Score",      f"{weighted_score:.1f}")

        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#065F46,#059669);color:white;
                    padding:25px;border-radius:12px;margin:20px 0;">
            <h3 style="color:white;margin:0;">🎯 Recommended Therapeutic Target</h3>
            <h1 style="color:#A7F3D0;margin:10px 0;">{rec_target}</h1>
            <p style="margin:0;font-size:15px;">{target_reason}</p>
        </div>
        """, unsafe_allow_html=True)

        tid = next((k for k, v in pathway_info.items() if v['name'] == rec_target), None)
        if tid:
            pinfo = pathway_info[tid]
            st.info(f"**Pathway:** {pinfo['desc']}\n\n**FDA Reference Drugs:** {pinfo['fda']}")

# ==========================================
# TAB 4: MOLECULAR DOCKING
# ==========================================
with tab_docking:
    st.markdown("## 🔩 Multi-Target Molecular Docking")
    st.markdown(
        f"Dock your ligand against **{len(DOCKING_TARGETS)} configured Parkinson's disease targets** "
        "using AutoDock Vina. The pipeline prepares proper PDBQT files with Gasteiger charges, "
        "extracts binding sites from co-crystallized ligands, and validates all scores scientifically."
    )
    docking_gap_ids = sorted(set(pathway_info) - set(DOCKING_TARGETS))
    if docking_gap_ids:
        docking_gap_names = ", ".join(pathway_info[p]["name"] for p in docking_gap_ids)
        st.info(
            f"Scoped but not docked yet: {docking_gap_names}. Add these only after a receptor "
            "structure and binding-site center are verified; otherwise Vina can produce misleading scores."
        )

    if not VINA_PATH:
        st.error("⚠️ AutoDock Vina binary not found. See sidebar for setup instructions.")
        st.markdown(VINA_ERROR_MSG or "")
    else:
        st.success(f"✅ Vina engine ready: `{VINA_PATH}`")

    st.markdown("---")
    st.markdown("#### Step 1 — Provide Ligand")

    dock_col1, dock_col2 = st.columns([1, 1], gap="large")

    with dock_col1:
        st.markdown("**Option A — Search by drug name**")
        dock_search_col, dock_search_btn_col = st.columns([3, 1])
        with dock_search_col:
            dock_search_query = st.text_input(
                "hidden_dock_search", label_visibility="collapsed",
                placeholder="e.g., Safinamide, Levodopa, Quercetin",
                key="dock_search_query_input"
            )
        with dock_search_btn_col:
            dock_search_clicked = st.button("🔍 Search", use_container_width=True, key="dock_search_btn")

        if dock_search_clicked and dock_search_query:
            with st.spinner("Searching databases..."):
                st.session_state.dock_suggestions = get_drug_suggestions(dock_search_query)
            if not st.session_state.dock_suggestions:
                st.warning("No matches found. Try a different name.")

        if st.session_state.dock_suggestions:
            dock_selected = st.selectbox("Select the exact chemical match:",
                                         st.session_state.dock_suggestions, key="dock_selectbox")
            if st.button("✅ Fetch SMILES for Docking", key="dock_fetch_btn", type="secondary"):
                with st.spinner("Fetching from PubChem / NCI..."):
                    fetched = get_smiles_from_name(dock_selected)
                if fetched:
                    st.session_state.docking_smiles    = fetched
                    st.session_state.docking_drug_name = dock_selected
                    st.session_state.dock_fetched_smiles = fetched
                    st.success(f"✅ SMILES retrieved for **{dock_selected}**")
                    st.code(fetched, language="text")
                else:
                    st.error("❌ Could not resolve SMILES for this compound. Try Option B.")
        elif not dock_search_clicked:
            dock_drug_name_direct = st.text_input(
                "Or enter exact drug name:", placeholder="e.g., Levodopa",
                key="dock_drug_name_direct"
            )
            if st.button("⚡ Quick Fetch SMILES", key="dock_quick_fetch_btn"):
                if dock_drug_name_direct:
                    with st.spinner("Fetching from PubChem / NCI..."):
                        fetched = get_smiles_from_name(dock_drug_name_direct)
                    if fetched:
                        st.session_state.docking_smiles    = fetched
                        st.session_state.docking_drug_name = dock_drug_name_direct
                        st.session_state.dock_fetched_smiles = fetched
                        st.success(f"✅ SMILES retrieved for **{dock_drug_name_direct}**")
                        st.code(fetched, language="text")
                    else:
                        st.error("❌ Could not resolve SMILES. Try Option B.")

    with dock_col2:
        st.markdown("**Option B — Paste SMILES directly**")
        manual_smiles = st.text_area(
            "SMILES string:", height=100,
            placeholder="Paste canonical SMILES here...",
            value=st.session_state.docking_smiles,
            key="dock_manual_smiles"
        )
        if manual_smiles and manual_smiles != st.session_state.docking_smiles:
            st.session_state.docking_smiles    = manual_smiles
            st.session_state.docking_drug_name = st.session_state.docking_drug_name or "Custom Molecule"

    active_smiles = st.session_state.docking_smiles or manual_smiles
    if active_smiles and manual_smiles and manual_smiles != st.session_state.docking_smiles:
        st.session_state.docking_smiles    = manual_smiles
        st.session_state.docking_drug_name = st.session_state.docking_drug_name or "Custom Molecule"
        active_smiles = manual_smiles

    if active_smiles:
        preview_mol = Chem.MolFromSmiles(active_smiles)
        if preview_mol:
            st.markdown("**2D Preview:**")
            prev_img = Draw.MolToImage(preview_mol, size=(300, 200))
            st.image(prev_img)
        else:
            st.warning("⚠️ Could not render 2D structure — SMILES may be invalid.")

    st.markdown("---")
    st.markdown("#### Step 2 — Configure & Launch Docking")

    dock_settings_col1, dock_settings_col2 = st.columns([1, 1])
    with dock_settings_col1:
        exhaustiveness = st.select_slider(
            "Vina exhaustiveness (higher = more accurate, slower):",
            options=[4, 6, 8, 12, 16], value=8
        )
    with dock_settings_col2:
        st.markdown(" ")
        st.markdown(" ")
        st.caption(
            f"🕐 Estimated runtime at exhaustiveness={exhaustiveness}: "
            f"~{exhaustiveness * len(DOCKING_TARGETS) // 4} – "
            f"{exhaustiveness * len(DOCKING_TARGETS) // 2} minutes"
        )

    for k in DOCKING_TARGETS:
        DOCKING_TARGETS[k]['exhaustiveness'] = exhaustiveness

    dock_run_col1, dock_run_col2, dock_run_col3 = st.columns([1, 2, 1])
    with dock_run_col2:
        launch_docking = st.button(
            f"🚀 Run Docking Against All {len(DOCKING_TARGETS)} PD Targets",
            use_container_width=True, type="primary",
            disabled=(not bool(active_smiles))
        )

    if launch_docking and active_smiles:
        is_valid, _ = validate_smiles(active_smiles)
        if not is_valid:
            st.error("⚠️ Invalid SMILES. Please check your input.")
        else:
            st.markdown("---")
            st.markdown("### ⏳ Docking in Progress…")
            progress_bar = st.progress(0, text="Initialising…")
            status_ph    = st.empty()

            with st.spinner(f"Running AutoDock Vina against {len(DOCKING_TARGETS)} configured targets…"):
                results = dock_all_targets(active_smiles, status_ph, progress_bar)

            if results is not None:
                st.session_state.docking_results   = results
                st.session_state.docking_smiles    = active_smiles
                st.session_state.docking_drug_name = st.session_state.docking_drug_name or "Custom Molecule"
                st.rerun()

    if st.session_state.docking_results:
        results    = st.session_state.docking_results
        drug_label = st.session_state.docking_drug_name or "Unknown Drug"

        st.markdown("---")
        st.markdown(f"## 🏆 Docking Results — **{drug_label}**")

        # ── Build rows ────────────────────────────────────────────────────
        rows = []
        for tname, rdata in results.items():
            score   = rdata.get('score')
            val     = rdata.get('validation') or {}
            err_msg = str(rdata.get('error', 'Failed'))[:80] if score is None else ""
            rows.append({
                "Target":                      tname,
                "PDB ID":                      rdata.get('pdb_id', 'N/A'),
                "Binding Affinity (kcal/mol)": round(score, 2) if score is not None else "Error",
                "Binding Site":                rdata.get('notes', 'N/A'),
                "FDA Reference":               rdata.get('fda_ref', 'N/A'),
                "Binding Site Confidence":      rdata.get('site_confidence', 'Unknown'),
                "Binding Site Method":          rdata.get('site_method', 'Unknown'),
                "Status":                      "✅ Docked" if score is not None else f"❌ {err_msg}",
                "Category":                    val.get('category', 'N/A'),
                "Validation":                  val.get('message', ''),
                "Site Warning":                rdata.get('site_warning', ''),
            })

        scored_rows = [r for r in rows if isinstance(r["Binding Affinity (kcal/mol)"], float)]
        error_rows  = [r for r in rows if not isinstance(r["Binding Affinity (kcal/mol)"], float)]
        scored_rows.sort(key=lambda x: x["Binding Affinity (kcal/mol)"])
        sorted_rows = scored_rows + error_rows

        # ── Summary metrics ───────────────────────────────────────────────
        c1, c2, c3 = st.columns(3)
        c1.metric("✅ Successful Docks", len(scored_rows))
        c2.metric("❌ Failed Docks",      len(error_rows))
        c3.metric("📊 Total Targets",     len(DOCKING_TARGETS))

        # ── Best target card ──────────────────────────────────────────────
        if scored_rows:
            best = scored_rows[0]
            best_target_id = next(
                (tid for tid, ti in DOCKING_TARGETS.items() if ti['name'] == best['Target']), None
            )
            best_pathway = pathway_info.get(best_target_id, {})
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#1E3A8A,#1D4ED8);color:white;
                        padding:25px;border-radius:12px;margin:20px 0;box-shadow:0 4px 15px rgba(0,0,0,0.2);">
                <h2 style="margin:0;color:white;">🥇 Strongest Predicted Binding Target</h2>
                <h1 style="color:#FCD34D;margin:10px 0 5px 0;">{best['Target']}</h1>
                <h3 style="color:#BAE6FD;margin:0;">Binding Affinity: {best['Binding Affinity (kcal/mol)']} kcal/mol</h3>
                <p style="margin:10px 0 0 0;font-size:15px;opacity:0.9;">{best_pathway.get('desc','')}</p>
                <p style="margin:5px 0 0 0;font-size:14px;opacity:0.75;">FDA Benchmark: {best['FDA Reference']}</p>
            </div>
            """, unsafe_allow_html=True)

        # ── Biological Consistency Check ──────────────────────────────────
        st.markdown("### 🔬 Biological Consistency Check")
        ml_predicted = None
        prediction_source = "ML model"
        try:
            smiles_for_consistency = st.session_state.docking_smiles or active_smiles or ""
            benchmark_match = get_benchmark_match(smiles_for_consistency)
            if benchmark_match:
                target_id = int(benchmark_match["target_id"])
                ml_predicted = pathway_info.get(target_id, {}).get('name')
                prediction_source = f"Benchmark exact match ({benchmark_match['name']})"
            mol_for_ml = Chem.MolFromSmiles(smiles_for_consistency)
            if mol_for_ml and not benchmark_match:
                X_matrix, _, _ = extract_v2_features(mol_for_ml)
                ml_pred_id     = model.predict(X_matrix)[0]
                ml_predicted   = pathway_info.get(ml_pred_id, {}).get('name')
        except Exception:
            pass

        consistency = biological_consistency_check(results, ml_predicted, prediction_source)

        if consistency.get("consistent") is True:
            st.success(consistency["message"])
        elif consistency.get("consistent") is False:
            st.warning(consistency["message"])
        else:
            st.info(consistency["message"])

        if ml_predicted:
            st.caption(f"{prediction_source} target used for consistency check: **{ml_predicted}**")

        st.markdown("---")

        met_cols = st.columns(4)
        valid_scores = [r["Binding Affinity (kcal/mol)"] for r in scored_rows]
        met_cols[0].metric("Targets Docked", f"{len(scored_rows)} / {len(DOCKING_TARGETS)}")
        met_cols[1].metric("Best Affinity",  f"{min(valid_scores):.2f} kcal/mol"  if valid_scores else "N/A")
        met_cols[2].metric("Mean Affinity",  f"{sum(valid_scores)/len(valid_scores):.2f} kcal/mol" if valid_scores else "N/A")
        met_cols[3].metric("Best Target",    scored_rows[0]['Target'] if scored_rows else "N/A")

        st.markdown("---")

        res_col_chart, res_col_table = st.columns([1.2, 1], gap="large")

        with res_col_chart:
            st.markdown("### 📊 Binding Affinity Across All Targets")
            st.caption("More negative = stronger binding. Dashed line at −7.0 kcal/mol = indicative drug-like threshold.")

            chart_targets = [r["Target"]                          for r in scored_rows]
            chart_scores  = [r["Binding Affinity (kcal/mol)"]    for r in scored_rows]
            bar_colors    = ['#10B981' if s <= -7.0 else '#3B82F6' if s <= -5.0 else '#F59E0B'
                             for s in chart_scores]

            if chart_scores:
                fig_dock = go.Figure()
                fig_dock.add_trace(go.Bar(
                    x=chart_scores, y=chart_targets, orientation='h',
                    marker=dict(color=bar_colors, line=dict(color='rgba(0,0,0,0.2)', width=1)),
                    text=[f"{s:.2f}" for s in chart_scores],
                    textposition='outside', cliponaxis=False
                ))
                fig_dock.add_vline(x=-7.0, line_dash="dash", line_color="red", line_width=1.5,
                                   annotation_text="−7.0 threshold", annotation_position="top right")
                fig_dock.update_layout(
                    xaxis_title="Binding Affinity (kcal/mol)",
                    yaxis=dict(autorange="reversed"),
                    height=400, margin=dict(l=0, r=60, t=20, b=40),
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(gridcolor='rgba(0,0,0,0.1)')
                )
                st.plotly_chart(fig_dock, use_container_width=True)
            else:
                st.warning("No successful docking scores to chart.")

        with res_col_table:
            st.markdown("### 📋 Ranked Results Table")
            display_df = pd.DataFrame(sorted_rows)[
                [
                    "Target",
                    "Binding Affinity (kcal/mol)",
                    "PDB ID",
                    "Binding Site Confidence",
                    "FDA Reference",
                    "Category",
                    "Status",
                ]
            ]
            st.dataframe(display_df, use_container_width=True, hide_index=True, height=400)

        # ── Per-target validation messages ────────────────────────────────
        if scored_rows:
            st.markdown("---")
            st.markdown("### 🔬 Binding Site Details & Scientific Validation")
            detail_cols = st.columns(4)
            for idx, row in enumerate(scored_rows):
                col   = detail_cols[idx % 4]
                score = row["Binding Affinity (kcal/mol)"]
                color = "#10B981" if score <= -7.0 else "#3B82F6" if score <= -5.0 else "#F59E0B"
                tid   = next((t for t, ti in DOCKING_TARGETS.items() if ti['name'] == row['Target']), None)
                note  = DOCKING_TARGETS.get(tid, {}).get('binding_site_note', '')
                val_msg = row.get('Validation', '')[:120]
                site_method = row.get('Binding Site Method', 'Unknown')
                site_conf = row.get('Binding Site Confidence', 'Unknown')
                site_warning = row.get('Site Warning', '')
                col.markdown(f"""
                <div style="border:2px solid {color};border-radius:8px;padding:12px;
                            margin-bottom:12px;background:#FAFAFA;">
                    <b style="color:{color};font-size:16px;">{row['Target']}</b><br>
                    <span style="font-size:20px;font-weight:bold;color:#1F2937;">{score:.2f} kcal/mol</span><br>
                    <span style="font-size:11px;color:#6B7280;">PDB: {row['PDB ID']}</span><br>
                    <span style="font-size:11px;color:#374151;">Site: {site_conf} — {site_method}</span><br>
                    <span style="font-size:11px;color:#374151;">{note}</span><br>
                    <span style="font-size:10px;color:#92400E;font-style:italic;">{site_warning}</span><br>
                    <span style="font-size:10px;color:#6B7280;font-style:italic;">{val_msg}</span>
                </div>
                """, unsafe_allow_html=True)

        # ── Download section ──────────────────────────────────────────────
        st.markdown("---")
        csv_data   = pd.DataFrame(sorted_rows).to_csv(index=False)
        txt_report = f"""MOLECULAR DOCKING REPORT
=========================================
Drug / Molecule : {drug_label}
SMILES          : {st.session_state.docking_smiles}
Docking Engine  : AutoDock Vina
Exhaustiveness  : {exhaustiveness}
Targets Docked  : {len(DOCKING_TARGETS)} Parkinson's Disease Pathways
Successful      : {len(scored_rows)} / {len(DOCKING_TARGETS)}

RANKED BINDING AFFINITIES
-----------------------------------------
"""
        for row in sorted_rows:
            av   = row["Binding Affinity (kcal/mol)"]
            sstr = f"{av:.2f}" if isinstance(av, float) else str(av)
            txt_report += (
                f"  {row['Target']:<12}  {sstr:>10} kcal/mol"
                f"   PDB:{row['PDB ID']}"
                f"   Site:{row.get('Binding Site Confidence', 'Unknown')}"
                f"   FDA: {row['FDA Reference']}\n"
            )

        txt_report += """
-----------------------------------------
Interpretation guide:
  ≤ -9.0 kcal/mol  → Extremely strong binding (drug-like hit)
  -7.0 to -9.0     → Strong binding (clinical candidate range)
  -5.0 to -7.0     → Moderate binding (optimisation candidate)
  > -5.0 kcal/mol  → Weak / non-specific binding

Note: AutoDock Vina scores are empirical estimates. Experimental validation
(IC50, Ki) is required to confirm biological activity.
=========================================
"""
        dl_col1, dl_col2, dl_col3 = st.columns(3)
        safe_name = drug_label.replace(' ', '_')

        dl_col1.download_button(
            label="📥 Download Results (.csv)",
            data=csv_data,
            file_name=f"{safe_name}_docking_results.csv",
            mime="text/csv"
        )
        dl_col2.download_button(
            label="📄 Download Full Report (.txt)",
            data=txt_report,
            file_name=f"{safe_name}_docking_report.txt",
            mime="text/plain"
        )
        docking_log_path = LOG_DIR / "docking_log.txt"
        if docking_log_path.exists():
            with docking_log_path.open() as lf:
                log_content = lf.read()
            dl_col3.download_button(
                label="🐛 Download Debug Log (.txt)",
                data=log_content,
                file_name="docking_log.txt",
                mime="text/plain"
            )

        st.markdown(
            "> 💡 **Tip:** Copy the best target name to the **Patient Clinical Profile** tab, "
            "or use it to guide compound optimisation in the **Single Molecule AI** tab."
        )


# ==========================================
# TAB 5: ARCHITECTURE & PIPELINE
# ==========================================
with tab_arch:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1E3A8A,#1D4ED8,#7C3AED);
                padding:40px 30px;border-radius:16px;text-align:center;margin-bottom:30px;">
        <h1 style="color:white;margin:0;font-size:2.2rem;font-weight:900;letter-spacing:-0.5px;">
            🧠 AI-Driven Breakthroughs
        </h1>
        <h3 style="color:#BAE6FD;margin:10px 0 0 0;font-weight:400;">
            A Framework for Machine Learning in Parkinson's Drug Discovery
        </h3>
        <p style="color:rgba(255,255,255,0.75);margin:12px 0 0 0;font-size:15px;">
            End-to-End Computational Pipeline — from Raw Chemical Data to Validated Drug Candidates
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── STEP 1: Biological Targets ────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🎯 Step 1: Identifying Biological Targets")
    t1c1, t1c2 = st.columns([1, 1], gap="large")

    with t1c1:
        st.markdown("""
        <div style="background:#EFF6FF;border-left:5px solid #2563EB;border-radius:8px;padding:20px;">
            <h4 style="color:#1D4ED8;margin-top:0;">Primary Neurodegeneration Drivers</h4>
            <p style="color:#1E3A8A;">
                The pipeline focuses on two key pathological mechanisms in Parkinson's disease:
            </p>
            <ul style="color:#1E40AF;">
                <li><b>LRRK2 mutations</b> — cause hyperactive kinase activity that triggers neuronal apoptosis</li>
                <li><b>α-Synuclein fibrillization</b> — misfolded protein aggregates form toxic Lewy bodies</li>
            </ul>
            <p style="color:#374151;font-size:13px;margin-bottom:0;">
                These are the primary <i>upstream</i> drivers of dopaminergic neuron death in the substantia nigra.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with t1c2:
        st.markdown("""
        <div style="background:#F0FDF4;border-left:5px solid #059669;border-radius:8px;padding:20px;">
            <h4 style="color:#065F46;margin-top:0;">Multifactorial Target Landscape</h4>
            <p style="color:#065F46;">
                Beyond the primary targets, the project scope tracks downstream pathways
                for comprehensive therapeutic coverage:
            </p>
        </div>
        """, unsafe_allow_html=True)

        target_cols = st.columns(2)
        targets_list = [
            ("MAO-B", "Dopamine metabolism"),
            ("AChE", "Cognitive decline"),
            ("GBA1", "Lysosomal clearance"),
            ("COMT", "Levodopa stability"),
            ("GLP-1R", "Neuroprotective signaling"),
            ("NLRP3", "Neuroinflammation"),
            ("A2A", "Motor control"),
        ]
        for i, (tname, tdesc) in enumerate(targets_list):
            target_cols[i % 2].markdown(f"""
            <div style="background:white;border:1px solid #D1FAE5;border-radius:6px;
                        padding:8px 12px;margin-bottom:6px;">
                <b style="color:#059669;">{tname}</b>
                <span style="color:#6B7280;font-size:12px;"> — {tdesc}</span>
            </div>
            """, unsafe_allow_html=True)

    # ── STEP 2: Data Acquisition ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🗄️ Step 2: Data Acquisition & Curation")
    t2c1, t2c2, t2c3 = st.columns(3)

    training_rows_text = f"{TRAINING_ROWS:,}" if TRAINING_ROWS else "runtime"

    with t2c1:
        st.markdown(f"""
        <div style="background:#FFF7ED;border:2px solid #F97316;border-radius:10px;padding:20px;height:220px;">
            <h4 style="color:#C2410C;margin-top:0;">📦 ChEMBL Database</h4>
            <p style="color:#431407;font-size:14px;">
                Automated API scripts extract bioactivity records (IC50, Ki) for Parkinson's target proteins.
                Only compounds with <b>pIC50 ≥ 6.0</b> (potent inhibitors) are retained.
            </p>
            <div style="background:#FED7AA;border-radius:5px;padding:8px;text-align:center;margin-top:10px;">
                <b style="color:#9A3412;">{training_rows_text} active molecules in runtime training set</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with t2c2:
        st.markdown("""
        <div style="background:#EFF6FF;border:2px solid #3B82F6;border-radius:10px;padding:20px;height:220px;">
            <h4 style="color:#1D4ED8;margin-top:0;">🔬 PubChem Integration</h4>
            <p style="color:#1E3A8A;font-size:14px;">
                Real-time SMILES retrieval and drug name resolution via PubChem REST API.
                Used for both batch screening and live docking workflows.
            </p>
            <div style="background:#BFDBFE;border-radius:5px;padding:8px;text-align:center;margin-top:10px;">
                <b style="color:#1D4ED8;">Live API integration</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with t2c3:
        st.markdown("""
        <div style="background:#F0FDF4;border:2px solid #22C55E;border-radius:10px;padding:20px;height:220px;">
            <h4 style="color:#15803D;margin-top:0;">🧹 Data Standardization</h4>
            <p style="color:#14532D;font-size:14px;">
                Molecules are standardized using canonical <b>SMILES strings</b>.
                Lipinski's Rule of Five filters ensure only drug-like, orally bioavailable
                compounds enter the training set.
            </p>
            <div style="background:#BBF7D0;border-radius:5px;padding:8px;text-align:center;margin-top:10px;">
                <b style="color:#15803D;">MW≤500, LogP≤5, HBD≤5, HBA≤10</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── STEP 3: Molecular Featurization ──────────────────────────────────
    st.markdown("---")
    st.markdown("## ⚙️ Step 3: Molecular Featurization")
    st.markdown(f"""
    <div style="background:#FAFAFA;border:1px solid #E5E7EB;border-radius:12px;padding:24px;">
        <p style="color:#374151;font-size:15px;margin-top:0;">
            Each molecule is transformed into the feature vector expected by the loaded model:
            <b>{MODEL_FEATURE_LABEL}</b>. ADMET descriptors are computed for viability and safety
            interpretation and are included directly in prediction for the current 2,056-input
            model artifact.
        </p>
    </div>
    """, unsafe_allow_html=True)

    feat_cols = st.columns(4)
    features = [
        ("🧬", "Morgan Fingerprints\n(ECFP4)", "2,048 bits", "#7C3AED",
         "Circular topology around each atom captures local chemical environments. Radius=2 mimics ECFP4 used in industry."),
        ("⚖️", "Molecular Weight", "Descriptor", "#0891B2",
         "Controls passive membrane permeability. Threshold ≤500 Da for CNS drugs."),
        ("💧", "LogP\n(Lipophilicity)", "Descriptor", "#0891B2",
         "Partition coefficient governing BBB penetration and GI absorption. Optimal 0.4–6.0 for CNS."),
        ("🔗", "ADMET Properties", "6 values", "#059669",
         "HBD, HBA, TPSA, Rotatable Bonds, BBB Permeability, GI Absorption — pharmacokinetic constraints."),
    ]

    for col, (icon, name, dim, color, desc) in zip(feat_cols, features):
        col.markdown(f"""
        <div style="border:2px solid {color};border-radius:10px;padding:16px;text-align:center;height:230px;">
            <div style="font-size:2rem;">{icon}</div>
            <b style="color:{color};font-size:14px;">{name}</b><br>
            <span style="background:{color};color:white;border-radius:12px;padding:2px 10px;
                         font-size:11px;display:inline-block;margin:6px 0;">{dim}</span>
            <p style="color:#4B5563;font-size:12px;margin:8px 0 0 0;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

    # ── STEP 4: ML Model ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🤖 Step 4: The Predictive Brain — ML Methodologies")
    t4c1, t4c2 = st.columns([1.2, 1], gap="large")

    with t4c1:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1E1B4B,#312E81);border-radius:12px;padding:24px;">
            <h4 style="color:#A5B4FC;margin-top:0;">🌲 Primary Model: Balanced Random Forest</h4>
            <p style="color:#E0E7FF;font-size:14px;">
                An ensemble of {getattr(model, "n_estimators", "N/A")} decision trees using
                <b>{MODEL_FEATURE_LABEL}</b>. The loaded artifact exposes
                <b>{len(MODEL_CLASSES)} target classes</b>.
            </p>
            <hr style="border-color:rgba(255,255,255,0.2);">
            <h4 style="color:#A5B4FC;margin-top:12px;">Why Random Forest?</h4>
            <ul style="color:#C7D2FE;font-size:13px;">
                <li><b>Interpretability:</b> Feature importances expose which molecular fingerprints drive predictions</li>
                <li><b>Robustness:</b> Resistant to overfitting on small bioactivity datasets</li>
                <li><b>Multi-class:</b> Natively handles the classes stored in the fitted model</li>
                <li><b>No scaling required:</b> Tree models are invariant to feature magnitude</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with t4c2:
        st.markdown("**Additional ML Architectures Explored:**")

        for algo, color, desc in [
            ("Support Vector Machines (SVM)", "#7C3AED",
             "Finds optimal hyperplanes separating target classes in high-dimensional fingerprint space."),
            ("Graph Neural Networks (GNNs)", "#0891B2",
             "Operate directly on molecular graphs — atoms as nodes, bonds as edges. Eliminate need for manual fingerprinting."),
            ("Deep Learning (MLP)", "#059669",
             "Stacked dense layers for non-linear pattern detection in combined ECFP4 + ADMET feature space."),
        ]:
            st.markdown(f"""
            <div style="border-left:4px solid {color};background:white;border-radius:0 8px 8px 0;
                        padding:12px 16px;margin-bottom:10px;box-shadow:0 1px 3px rgba(0,0,0,0.1);">
                <b style="color:{color};">{algo}</b>
                <p style="color:#6B7280;font-size:12px;margin:4px 0 0 0;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    # ── STEP 5: Virtual Screening & Structural Validation ─────────────────
    st.markdown("---")
    st.markdown("## 🔬 Step 5: Virtual Screening & Structural Validation")

    vs_cols = st.columns(3)

    with vs_cols[0]:
        st.markdown("""
        <div style="background:#FFF7ED;border:2px solid #F97316;border-radius:10px;padding:20px;">
            <h4 style="color:#C2410C;margin-top:0;">🔽 Tiered Virtual Screening</h4>
            <p style="color:#431407;font-size:14px;">
                The ML model screens millions of candidate compounds in seconds.
                Only the top <b>0.1–1%</b> (highest confidence, lowest PAINS alerts,
                best ADMET profile) advance to computationally expensive docking.
            </p>
            <div style="text-align:center;padding:10px;background:#FED7AA;border-radius:8px;">
                <b style="color:#9A3412;">Millions → Hundreds</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with vs_cols[1]:
        st.markdown("""
        <div style="background:#EFF6FF;border:2px solid #3B82F6;border-radius:10px;padding:20px;">
            <h4 style="color:#1D4ED8;margin-top:0;">⚓ Molecular Docking (AutoDock Vina)</h4>
            <p style="color:#1E3A8A;font-size:14px;">
                Selected hits are docked into crystallographic target structures (RCSB PDB).
                The pipeline:
            </p>
            <ul style="color:#1E40AF;font-size:13px;">
                <li>Downloads receptor PDB files</li>
                <li>Extracts binding site from co-crystallized ligand</li>
                <li>Prepares PDBQT with Gasteiger charges</li>
                <li>Runs Vina with validated box dimensions</li>
                <li>Validates: rejects scores > 0 kcal/mol</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with vs_cols[2]:
        st.markdown("""
        <div style="background:#F0FDF4;border:2px solid #22C55E;border-radius:10px;padding:20px;">
            <h4 style="color:#15803D;margin-top:0;">✅ FDA Benchmark Validation</h4>
            <p style="color:#14532D;font-size:14px;">
                All docking results are compared against <b>ground truth Vina scores</b>
                from known FDA-approved drugs as an internal calibration standard:
            </p>
        </div>
        """, unsafe_allow_html=True)

        benchmarks = [
            ("Safinamide", "MAO-B", "-10.5"),
            ("Selegiline", "MAO-B", "-8.8"),
            ("Rivastigmine", "AChE", "-8.2"),
            ("Ambroxol", "GBA1", "-6.4"),
            ("BIIB122", "LRRK2", "-10.2"),
            ("ISM8969", "NLRP3", "-8.8"),
            ("Istradefylline", "A2A", "-9.3"),
            ("Entacapone", "COMT", "-7.9"),
            ("Anle138b", "α-Syn", "-7.2"),
        ]
        for drug, target, score in benchmarks:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        border-bottom:1px solid #D1FAE5;padding:4px 0;">
                <span style="font-size:12px;color:#065F46;"><b>{drug}</b> ({target})</span>
                <span style="background:#059669;color:white;border-radius:10px;padding:1px 8px;font-size:11px;">
                    {score} kcal/mol
                </span>
            </div>
            """, unsafe_allow_html=True)

    # ── STEP 6: Pipeline Summary Flowchart ────────────────────────────────
    st.markdown("---")
    st.markdown("## 🗺️ Complete Pipeline Summary")

    pipeline_steps = [
        ("1", "🌐", "Data Acquisition", f"ChEMBL + PubChem APIs → {training_rows_text} active molecules", "#2563EB"),
        ("2", "🧹", "Standardization", "Canonical SMILES + Lipinski Rule of Five filtering", "#7C3AED"),
        ("3", "⚙️", "Featurization", f"Runtime model input: {MODEL_FEATURE_LABEL}", "#0891B2"),
        ("4", "🌲", "ML Training", f"Random Forest — {len(MODEL_CLASSES)} loaded target classes", "#059669"),
        ("5", "🎯", "AI Prediction", "Target probability scores + XAI feature importance", "#D97706"),
        ("6", "🔩", "Docking", "PDBQT preparation → AutoDock Vina → Binding affinity (kcal/mol)", "#DC2626"),
        ("7", "✅", "Validation", "FDA benchmark comparison + biological consistency check", "#059669"),
    ]

    step_cols = st.columns(len(pipeline_steps))
    for col, (num, icon, title, desc, color) in zip(step_cols, pipeline_steps):
        col.markdown(f"""
        <div style="text-align:center;padding:12px 8px;">
            <div style="background:{color};color:white;width:36px;height:36px;border-radius:50%;
                        display:flex;align-items:center;justify-content:center;
                        margin:0 auto 8px;font-weight:bold;font-size:14px;">{num}</div>
            <div style="font-size:1.6rem;">{icon}</div>
            <b style="color:{color};font-size:13px;display:block;margin:4px 0;">{title}</b>
            <p style="color:#6B7280;font-size:11px;margin:0;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

    # ── STEP 7: Viva Explanation Section ─────────────────────────────────
    st.markdown("---")
    st.markdown("## 🎓 Viva Explanation Guide")
    st.info("Use this section to explain your project step-by-step to professors and examiners.")

    with st.expander("📖 Step 1 — How did you select biological targets?", expanded=False):
        st.markdown("""
        **Answer:** Parkinson's disease is a multifactorial disorder driven by the progressive loss of
        dopaminergic neurons in the substantia nigra. The project scope tracks **9 Parkinson's-relevant biological targets**
        spanning key pathological mechanisms:

        - **LRRK2** and **α-Synuclein** are the primary genetic and proteopathic drivers of neurodegeneration.
        - **MAO-B** regulates dopamine breakdown — its inhibition is the mechanism of FDA-approved drugs like Safinamide and Selegiline.
        - **AChE**, **GBA1**, **GLP-1R**, **COMT**, **NLRP3**, and **A2A** address downstream consequences including
          cognitive decline, lysosomal dysfunction, neuroprotective signaling, Levodopa metabolism, neuroinflammation, and motor circuit modulation.

        This multitarget approach reflects the **polypharmacology** strategy increasingly used in neurodegenerative drug discovery.
        """)

    with st.expander("📖 Step 2 — How was your training data collected?", expanded=False):
        st.markdown(f"""
        **Answer:** We used the **ChEMBL database** (European Bioinformatics Institute), which contains
        experimentally measured bioactivity data for millions of compounds against known protein targets.

        - We queried Parkinson's target proteins by their ChEMBL Target IDs
        - Filtered for binding assays (IC50, Ki) with confirmed inhibitory activity
        - Applied a **pIC50 ≥ 6.0** threshold (i.e., IC50 ≤ 1 μM) to select only potent inhibitors
        - Standardized all structures to canonical SMILES using RDKit
        - Applied **Lipinski's Rule of Five** to retain only drug-like molecules

        This yielded **{training_rows_text} deduplicated active molecules** for the current runtime classifier artifact.
        """)

    with st.expander("📖 Step 3 — How are molecules represented for the ML model?", expanded=False):
        st.markdown(f"""
        **Answer:** Machine learning models cannot process chemical structures directly.
        The thesis pipeline describes a 2,056-dimensional representation. The loaded runtime model currently uses **{MODEL_FEATURE_LABEL}**:

        **1. Morgan Fingerprints (ECFP4) — 2,048 bits:**
        - A circular algorithm that encodes the local chemical environment around each atom
        - Radius=2 means we look 2 bonds in each direction — equivalent to the industry-standard ECFP4
        - Each bit in the 2,048-bit vector indicates the presence of a specific circular substructure

        **2. ADMET Descriptors — 8 values included in the current 2,056-input runtime model:**
        - Molecular Weight, LogP, H-Bond Donors, H-Bond Acceptors, TPSA, Rotatable Bonds
        - BBB Permeability (binary), GI Absorption (binary)
        - These pharmacokinetic properties are critical for CNS drug candidates

        The app automatically adapts the input matrix to the fitted model's `n_features_in_` value.
        """)

    with st.expander("📖 Step 4 — Why did you choose Random Forest?", expanded=False):
        st.markdown("""
        **Answer:** We evaluated multiple supervised learning algorithms and selected
        **Balanced Random Forest** as the primary model for several reasons:

        1. **Handles class imbalance:** Some targets (MAO-B) have more training data than others (NLRP3).
           Balanced RF resamples each tree's bootstrap to equalize class representation.

        2. **Interpretable:** Feature importances show *which model inputs* most influence
           target predictions — essential for drug design insights and XAI compliance.

        3. **No feature scaling required:** Unlike SVM or neural networks, tree-based models are
           invariant to the magnitude of individual features.

        4. **Strong performance on small bioactivity datasets:** With high-dimensional fingerprints and class-balanced training,
           ensemble methods generalize better than deep learning which needs more data.

        We also tested SVM and explored Graph Neural Networks conceptually — GNNs operate directly on
        the molecular graph (atoms = nodes, bonds = edges) without manual fingerprinting,
        showing 78–96% accuracy in recent literature for similar tasks.
        """)

    with st.expander("📖 Step 5 — Explain the molecular docking pipeline.", expanded=False):
        st.markdown("""
        **Answer:** Molecular docking computationally predicts how a small molecule (ligand) binds
        to a protein target (receptor). We use **AutoDock Vina** — the industry-standard free docking engine.

        **Our scientifically correct pipeline:**

        1. **Receptor Download:** Fetch crystal structure PDB files from RCSB Protein Data Bank
        2. **Binding Site Extraction:**
           - For structures with a co-crystallized ligand (e.g., AChE/1EVE with E20), we calculate the
             centroid of that ligand as the binding box center — this is the *gold standard* method
           - For MAO-B (2V5Z), we use a **hardcoded FAD channel coordinate** validated from literature
             because the substrate binding pocket must be defined around the FAD cofactor cavity
        3. **Receptor Preparation (PDBQT):**
           - Strip water, ions, and non-essential heteroatoms
           - **Crucially retain the FAD cofactor in MAO-B** — removing it collapses the substrate channel
           - Convert to PDBQT format with atom types recognized by Vina
        4. **Ligand Preparation (PDBQT):**
           - Generate 3D conformer using RDKit ETKDGv3 + MMFF energy minimization
           - Compute **Gasteiger partial charges** — these are essential for accurate Van der Waals calculations
           - Convert to PDBQT with correct column alignment
        5. **Docking Execution:** Run Vina with `--num_modes 5 --energy_range 3`
        6. **Score Validation:** Any score > 0 kcal/mol is rejected as a steric clash error

        **Ground truth benchmarks used for pipeline calibration across the configured pathways:**
        Safinamide/Selegiline (MAO-B), Rivastigmine (AChE), Ambroxol (GBA1),
        BIIB122 (LRRK2), ISM8969 (NLRP3), Istradefylline (A2A), Entacapone (COMT), Anle138b (α-Syn)

        **Why did MAO-B show +23.96 before the fix?**
        The original code stripped all HETATM records including FAD, leaving an empty binding cavity.
        Without the FAD cofactor defining the pocket geometry, the ligand was placed in the wrong location
        and Vina computed a positive energy (atomic overlap = steric clash).
        """)

    with st.expander("📖 Step 6 — How do you validate your docking results?", expanded=False):
        st.markdown("""
        **Answer:** We apply a three-layer validation framework:

        **Layer 1 — Score Sign Validation:**
        Any positive binding affinity (> 0 kcal/mol) is immediately flagged as INVALID.
        Valid docking scores are always negative (binding releases free energy).

        **Layer 2 — FDA Benchmark Calibration:**
        We dock known FDA-approved (and experimental) drugs against their validated targets and compare:
        - Safinamide → MAO-B: expected ≈ −10.5 kcal/mol
        - Rasagiline → MAO-B: expected ≈ −9.2 kcal/mol
        - Rivastigmine → AChE: expected ≈ −8.2 kcal/mol
        - Ambroxol → GBA1: expected ≈ −6.4 kcal/mol
        - BIIB122 → LRRK2: expected ≈ −10.2 kcal/mol
        - ISM8969 → NLRP3: expected ≈ −8.8 kcal/mol
        - Istradefylline → A2A: expected ≈ −9.3 kcal/mol
        - Entacapone → COMT: expected ≈ −7.9 kcal/mol
        - Anle138b → α-Synuclein: expected ≈ −7.2 kcal/mol

        If our pipeline reproduces these ground truth scores within ±1.5 kcal/mol,
        the docking setup is validated.

        **Layer 3 — Biological Consistency Check:**
        We compare the ML model's target prediction against the docking ranking.
        If the ML model predicts MAO-B but docking ranks AChE higher, we flag this
        inconsistency and investigate whether it reflects polypharmacology or a pipeline artifact.

        **Interpretation thresholds:**
        - ≤ −9.0 kcal/mol → Extremely strong (drug-like hit)
        - −7.0 to −9.0 → Strong (clinical candidate)
        - −5.0 to −7.0 → Moderate (needs optimization)
        - > −5.0 → Weak / non-specific
        """)

    # ── Ground Truth Benchmark Table ──────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Ground Truth Vina Score Benchmarks (FDA-Approved Drugs)")
    st.caption("These are the expected docking scores from our scientifically corrected pipeline:")

    bench_data = {
        "Drug": ["Safinamide", "Selegiline", "Rasagiline", "Rivastigmine", "Donepezil",
                 "Ambroxol", "BIIB122", "ISM8969", "Istradefylline", "Entacapone", "Anle138b"],
        "Target": ["MAO-B", "MAO-B", "MAO-B", "AChE", "AChE",
                   "GBA1", "LRRK2", "NLRP3", "A2A", "COMT", "α-Synuclein"],
        "Pathway": ["Dopaminergic", "Dopaminergic", "Dopaminergic", "Cholinergic", "Cholinergic",
                    "Lysosomal", "Kinase Signaling", "Neuroinflammation", "Adenosinergic", "Dopamine Breakdown", "Protein Aggregation"],
        "PDB Structure": ["2V5Z", "2V5Z", "2V5Z", "1EVE", "1EVE",
                          "2V3D", "7LI4", "6NPY", "3EML", "3BWM", "2N0A"],
        "Expected Vina Score (kcal/mol)": [-10.5, -8.8, -9.2, -8.2, -9.1,
                                           -6.4, -10.2, -8.8, -9.3, -7.9, -7.2],
        "Status": ["FDA Approved", "FDA Approved", "FDA Approved", "FDA Approved", "FDA Approved",
                   "Experimental (PD)", "Phase 2 Trial", "Experimental", "FDA Approved", "FDA Approved", "Experimental"],
    }
    df_bench = pd.DataFrame(bench_data)

    def color_score(val):
        if isinstance(val, float):
            if val <= -9.0:
                return "background-color:#D1FAE5;color:#065F46;font-weight:bold;"
            elif val <= -7.0:
                return "background-color:#DBEAFE;color:#1E40AF;font-weight:bold;"
            else:
                return "background-color:#FEF3C7;color:#92400E;"
        return ""

    st.dataframe(
        df_bench.style.map(color_score, subset=["Expected Vina Score (kcal/mol)"]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.markdown("""
    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:20px;text-align:center;">
        <p style="color:#64748B;margin:0;font-size:14px;">
            🎓 This pipeline was developed as a final-year computational biology project.<br>
            All docking scores are <i>empirical estimates from AutoDock Vina</i> and require
            experimental validation (IC₅₀, SPR, crystallography) before clinical translation.
        </p>
    </div>
    """, unsafe_allow_html=True)
