"""Check the packed PRISM path against independent graph and descriptor computations."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from model.getdata import smiles2graph
from model.graph_features import make_arrays, prepare_shards
from model.mpn_vas_st import PRISMPriorEncoder
from model.packed import GraphStore, NeighborSum, collate_graphs, encode_many, graph_rows


class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.names = ["CCO", "CC(C)(C)O", "O", "C[C@H](N)C(=O)O", "c1ccccn1", "Cl.CC"]
        cls.graphs = smiles2graph(cls.names)

    def setUp(self):
        torch.manual_seed(17)

    def net(self, atom=True, globals_on=False, depth=3, prior=0):
        return PRISMPriorEncoder(133, 14, 8 if globals_on else 0, hidden_dim=24,
                                 projection_dim=8, dropout_rate=0.2, cov_num=depth,
                                 atom_messages=atom, property_index=prior, tau=0.1).eval()

    def test_gather_adjoint(self):
        # A three-atom chain plus an isolated atom. Zero is the dummy slot.
        nb = torch.tensor([[2, 0], [1, 3], [2, 0], [0, 0]])
        x = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda h: NeighborSum.apply(h, nb), (x,)))

    def test_atom_bond_and_parallel_gradients(self):
        rows = graph_rows(self.names, "cpu", globals_on=True)
        ids = [2, 0, 3, 1, 4, 1, 5]
        packed = collate_graphs([rows[i] for i in ids])
        graphs = [self.graphs[i] for i in ids]
        for atom, depth, globals_on in ((True, 3, True), (True, 1, False), (False, 3, False)):
            with self.subTest(atom=atom, depth=depth):
                nets = [self.net(atom, globals_on, depth) for _ in range(2)]
                ref = torch.stack([m(graphs) for m in nets], 1)
                actual = encode_many(nets, packed)
                torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
                params = [p for m in nets for p in m.parameters() if p.requires_grad]
                expected = torch.autograd.grad(ref.square().sum(), params, allow_unused=True)
                grads = torch.autograd.grad(actual.square().sum(), params, allow_unused=True)
                for a, b in zip(grads, expected):
                    torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-6)

    def test_all_prior_targets_and_losses(self):
        names = [s for s in self.names if s != "O"]
        data = make_arrays(names, pretrain=True, globals_on=False, bonds=False)
        mols = [Chem.MolFromSmiles(s) for s in names]
        props = [[[getattr(Descriptors, f"{prefix}_VSA{i}")(m) for i in range(1, size+1)]
                  for prefix, size in (("SMR", 10), ("SlogP", 10), ("PEOE", 14))] for m in mols]
        graphs = smiles2graph(names, properties=props)
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeChirality=True)
        for p in (0, 1, 2, None):
            with self.subTest(prior=p):
                batch = GraphStore([data], "cpu", prior=p).batch(range(len(names)))
                model = self.net(prior=p)
                if p is None:
                    for m, row in zip(mols, batch.prior):
                        fp = generator.GetFingerprint(m)
                        arr = np.zeros(2048, dtype=np.uint8)
                        DataStructs.ConvertToNumpyArray(fp, arr)
                        np.testing.assert_array_equal(arr, row.numpy())
                else:
                    torch.testing.assert_close(batch.prior, model.get_property(graphs))
                for k in (2, None):
                    torch.testing.assert_close(model.get_loss(batch, topk=k),
                                               model.get_loss(graphs, topk=k), atol=1e-5, rtol=1e-5)

    def test_repeated_observations_do_not_share_labels(self):
        rows = graph_rows(["CO", "CCC", "CO"], "cpu", labels=[1.0, -1.0, 4.0])
        self.assertEqual(len(rows[0].store), 2)
        batch = collate_graphs([rows[2], rows[1], rows[0]])
        torch.testing.assert_close(batch.y, torch.tensor([4., -1., 1.]))
        values = self.net()(batch)
        torch.testing.assert_close(values[0], values[2])

    def test_shard_identity_filter_and_variable_degree(self):
        with tempfile.TemporaryDirectory() as d:
            def prepare(names):
                return prepare_shards(names, d, workers=1)
            simple = prepare(["O", "CCO"])
            self.assertEqual(simple, prepare(["O", "CCO"]))
            self.assertNotEqual(simple, prepare(["CCO", "O"]))
            branched = prepare(["CC(C)(C)O"])
            store = GraphStore(simple + branched, "cpu", prior=None)
            self.assertEqual(store.smiles, ["CCO", "CC(C)(C)O"])
            net = self.net()
            torch.testing.assert_close(net(store.batch([1, 0])), net([self.graphs[1], self.graphs[0]]))

    def test_pretrain_split_and_singleton_tail(self):
        from pretrain import train_packed

        names = ["C" * i for i in range(2, 14)]
        data = make_arrays(names, pretrain=True, globals_on=False, bonds=False)
        store = GraphStore([data], "cpu", prior=0)
        seen = []
        original = store.batch

        def observe(ids):
            seen.append(list(ids))
            return original(ids)

        store.batch = observe
        with tempfile.TemporaryDirectory() as d:
            train_packed(self.net(), store, d, num_epochs=1, batch_size=4, seed=7)
            with (Path(d) / "split.csv").open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual([r["smiles"] for r in records], names)
            self.assertEqual([len(ids) for ids in seen], [4, 5, 3])
            self.assertEqual(sorted(sum(seen, [])), list(range(12)))
            self.assertTrue(all(records[i]["split"] == "val" for i in seen[-1]))
            self.assertTrue((Path(d) / "best_model.pth").is_file())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_autocast_backprop(self):
        rows = graph_rows(self.names, "cuda")
        batch = collate_graphs(rows)
        nets = [self.net().cuda().train() for _ in range(2)]
        out = encode_many(nets, batch)
        self.assertEqual(out.dtype, torch.float32)
        out.square().mean().backward()
        for net in nets:
            grad = net.mpn.encoder.W_i.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
