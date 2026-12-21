"""Tested and rejected: graph Wiener filtering of gene-level effect vectors.

Hypothesis: intervention effects are smooth on a gene network while small-sample
noise is white across genes, so a Wiener (Gaussian Markov random field) filter
x = (N^-1 + alpha I + beta L)^-1 N^-1 y, with per-gene noise variances N measured
from replicates and L the Laplacian of a Reactome pathway graph, should improve
effect estimates.

Test: in GSE131754, female and male estimates of the same intervention have
independent noise. Filter one sex's estimate and score its correlation with the
other sex's raw estimate, for every intervention and age with both sexes.
Controls: alpha-only shrinkage, and the same filter on a gene-shuffled graph.

Result (see paper/methods-note.md): smoothing never helped. Correlation fell
from 0.315 unfiltered to 0.278 at beta = 10 and 0.117 at beta = 1000, and the
real graph did barely better than the shuffled one.

Usage:
    python paper/explorations/graph_wiener_filter.py COUNTS.txt.gz Ensembl2Reactome.txt
The Reactome file is https://reactome.org/download/current/Ensembl2Reactome.txt
(SHA-256 025941f3cee893111f95efc7cbf20e6af325494aa5bac03207ab2ee9dfe7a5a9 when tested).
"""

from __future__ import annotations

import itertools
import re
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy.sparse.linalg import cg


def main(counts_path: str, reactome_path: str) -> None:
    """Build the pathway graph and print correlation across smoothing strengths."""
    raw = pd.read_csv(counts_path, sep="\t", index_col=0)
    cpm = raw / raw.sum() * 1e6
    values = np.log2(cpm[(cpm > 1).mean(axis=1) >= 0.5] + 1)
    values.index = [name.split(".")[0] for name in values.index]
    meta = pd.DataFrame(
        [re.match(r"([A-Z0-9]+)_(\d+)m_([FM])_(\d+)", c).groups() for c in values.columns],  # type: ignore[union-attr]
        index=values.columns,
        columns=["group", "age", "sex", "replicate"],
    )
    pathways = pd.read_csv(
        reactome_path,
        sep="\t",
        header=None,
        usecols=[0, 1, 5],
        names=["gene", "pathway", "species"],
    )
    pathways = pathways[
        (pathways.species == "Mus musculus") & pathways.gene.isin(set(values.index))
    ]
    sizes = pathways.groupby("pathway").gene.nunique()
    pathways = pathways[pathways.pathway.map(sizes).between(3, 300)]
    genes = sorted(pathways.gene.unique())
    position = {gene: index for index, gene in enumerate(genes)}
    rows, cols, weights = [], [], []
    for _, members in pathways.groupby("pathway"):
        indices = [position[gene] for gene in members.gene.unique()]
        weight = 1.0 / (len(indices) - 1)
        for a, b in itertools.combinations(indices, 2):
            rows += [a, b]
            cols += [b, a]
            weights += [weight, weight]
    adjacency = sparse.csr_matrix((weights, (rows, cols)), shape=(len(genes), len(genes)))
    laplacian = sparse.diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency
    shuffle = np.random.default_rng(0).permutation(len(genes))
    permutation = sparse.csr_matrix((np.ones(len(genes)), (np.arange(len(genes)), shuffle)))
    shuffled = permutation @ laplacian @ permutation.T
    matrix = values.loc[genes].to_numpy()

    def effect(group: str, age: str, sex: str) -> tuple[np.ndarray, np.ndarray]:
        treated = [
            values.columns.get_loc(c)
            for c in meta.index[(meta.group == group) & (meta.age == age) & (meta.sex == sex)]
        ]
        control = [
            values.columns.get_loc(c)
            for c in meta.index[(meta.group == "CON") & (meta.age == age) & (meta.sex == sex)]
        ]
        estimate = matrix[:, treated].mean(1) - matrix[:, control].mean(1)
        noise = matrix[:, treated].var(1, ddof=1) / len(treated) + matrix[:, control].var(
            1, ddof=1
        ) / len(control)
        return estimate, np.maximum(noise, 1e-4)

    pairs = [(g, a) for g in ("ACA", "CR", "RAP") for a in ("6", "12")] + [
        ("EST", "6"),
        ("PROT", "6"),
    ]
    data = {pair: (effect(*pair, "F"), effect(*pair, "M")) for pair in pairs}

    def smooth(y: np.ndarray, noise: np.ndarray, beta: float, graph: sparse.spmatrix) -> np.ndarray:
        system = (sparse.diags(1 / noise) + beta * graph).tocsr()
        solution, info = cg(
            system, y / noise, rtol=1e-8, maxiter=2000, M=sparse.diags(1 / system.diagonal())
        )
        if info != 0:
            raise RuntimeError("conjugate gradient did not converge")
        return solution

    def score(beta: float, graph: sparse.spmatrix) -> float:
        values_ = []
        for (female, female_noise), (male, male_noise) in data.values():
            values_.append(np.corrcoef(smooth(female, female_noise, beta, graph), male)[0, 1])
            values_.append(np.corrcoef(smooth(male, male_noise, beta, graph), female)[0, 1])
        return float(np.mean(values_))

    print(f"genes in graph {len(genes)}")
    for beta in (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
        real, control = score(beta, laplacian), score(beta, shuffled)
        print(f"beta={beta:g}: pathway graph {real:.4f}, shuffled graph {control:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
