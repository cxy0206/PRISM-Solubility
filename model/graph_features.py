"""CPU-only graph preparation. Workers never initialize CUDA or store embeddings."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from joblib import Parallel, delayed
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

from model.atom import get_multi_hot_atom_featurizer
from model.bond import MultiHotBondFeaturizer

ATOM = get_multi_hot_atom_featurizer('V1')
BOND = MultiHotBondFeaturizer()
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
SHARD_SIZE = 5000


def global_features(mol):
    return np.asarray([
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
        Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol), Descriptors.NumAromaticRings(mol),
        Descriptors.NumAliphaticRings(mol),
    ], dtype=np.float32)


def _priors(mol):
    # Preserve the published ten SlogP bins, including their original ordering.
    vsa = np.concatenate((rdMolDescriptors.SMR_VSA_(mol),
                          rdMolDescriptors.SlogP_VSA_(mol)[:10],
                          rdMolDescriptors.PEOE_VSA_(mol))).astype(np.float32)
    return vsa, MORGAN.GetFingerprintAsNumPy(mol)


def make_arrays(smiles, *, pretrain, globals_on, bonds):
    """Store local, symmetric neighbor indices. Only pretraining filters edgeless graphs."""
    names, atoms, bond_sums, neighbors, pairs, features = [], [], [], [], [], []
    counts, edge_counts, priors, fps, globals_ = [], [], [], [], []
    for name in smiles:
        mol = Chem.MolFromSmiles(name) if isinstance(name, str) else None
        if mol is None or not mol.GetNumAtoms() or (pretrain and not mol.GetNumBonds()):
            if pretrain:
                continue
            raise ValueError(f"Invalid molecule: {name!r}")
        if pretrain:
            try:
                vsa, fp = _priors(mol)
            except (ValueError, RuntimeError):
                continue
            if not np.isfinite(vsa).all():
                continue
            priors.append(vsa)
            fps.append(fp)
        if globals_on:
            globals_.append(global_features(mol))
        n = mol.GetNumAtoms()
        names.append(name)
        counts.append(n)
        edge_counts.append(mol.GetNumBonds())
        atoms.extend(ATOM(a) for a in mol.GetAtoms())
        rows = [[] for _ in range(n)]
        sums = np.zeros((n, len(BOND)), dtype=np.float32)
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bf = BOND(bond)
            rows[u].append(v)
            rows[v].append(u)
            sums[u] += bf
            sums[v] += bf
            if bonds:
                pairs.append((u, v))
                features.append(bf)
        neighbors.extend(rows)
        bond_sums.append(sums)
    if not names:
        return dict(smiles=np.array([], dtype=str))
    width = max(1, max(map(len, neighbors)))
    nb = np.full((len(atoms), width), -1, dtype=np.int32)
    for i, row in enumerate(neighbors):
        nb[i, :len(row)] = row
    arrays = dict(smiles=np.asarray(names), counts=np.asarray(counts, dtype=np.int64),
                  x=np.asarray(atoms, dtype=np.float32), bond_sum=np.concatenate(bond_sums),
                  neighbors=nb)
    if bonds:
        arrays.update(edge_counts=np.asarray(edge_counts, dtype=np.int64),
                      endpoints=np.asarray(pairs, dtype=np.int32).reshape(-1, 2),
                      edge_attr=np.asarray(features, dtype=np.uint8).reshape(-1, len(BOND)))
    if globals_on:
        arrays["global_features"] = np.asarray(globals_)
    if pretrain:
        arrays["vsa"] = np.stack(priors)
        arrays["fp"] = np.packbits(np.stack(fps), axis=1)
    return arrays


def _write_shard(path, names, globals_on, bonds):
    if path.is_file():
        return
    data = make_arrays(names, pretrain=True, globals_on=globals_on, bonds=bonds)
    # Publish only complete archives, even with simultaneous training processes.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open('wb') as stream:
            np.savez(stream, **data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def prepare_shards(smiles, directory, *, globals_on=False, bonds=False, workers=4):
    """Share a content-addressed cache across the four pretraining invocations."""
    if workers < 1:
        raise ValueError("workers must be positive")
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    version = hashlib.sha256(rdBase.rdkitVersion.encode())
    for file in (__file__, Path(__file__).with_name('atom.py'), Path(__file__).with_name('bond.py')):
        version.update(Path(file).read_bytes())
    paths, jobs = [], []
    for start in range(0, len(smiles), SHARD_SIZE):
        block = smiles[start:start + SHARD_SIZE]
        key = version.copy()
        key.update(json.dumps([globals_on, bonds, block]).encode())
        path = directory / (key.hexdigest() + '.npz')
        paths.append(path)
        if not path.is_file():
            jobs.append((path, block))
    print(f"[cache] {len(paths)} shards, building {len(jobs)} in {directory}", flush=True)
    if jobs:
        Parallel(n_jobs=min(workers, len(jobs)), verbose=5)(
            delayed(_write_shard)(path, block, globals_on, bonds) for path, block in jobs
        )
    return paths
