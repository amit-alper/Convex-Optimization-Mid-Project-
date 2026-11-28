# 06 Fold strain

**Question.** At `trusted_mds_lm`'s final points, many edges the ensemble trusts still have
|r| > delta. Are these errors regional (folded or crumpled regions) or scattered?

**Why it matters.** Regional errors need a regional move, such as re-embedding or reflecting a
whole region. Scattered errors do not.

**Process.** `solvers/trusted_mds_lm.py` through the course runner at 20 s on B_1, C_1, D_1.
Trusted edges are those with ensemble score < 0.3 (graph detectors). With 3% noise, nearly all
correct edges should fit within delta. A node's *strain* is the share of its trusted edges with
|r| > delta.

```sh
python -B experiments/06-fold-strain/run.py              # about 1.5 minutes
python -B experiments/06-fold-strain/run.py --plot-only
```

**Outputs** in `results/06-fold-strain/`:

| File | Made by |
|---|---|
| `figures/process.png` | `experiments/flowcharts.py`: flow chart of this experiment's process |
| `tables/strain.csv` | objective, trusted edges, unfit trusted edges, mean strain per instance |
| `tables/trusted_mds_lm-<instance>-20s.npy` | the solver's positions |
| `figures/strain-<instance>-20s.png` | positions shaded by strain; red = unfit trusted edges |

**Result.**

| Instance | Unfit trusted edges | Nodes with strain > 0.5 |
|---|---|---|
| B_1 | 1,774 of 7,254 (24%) | 9% |
| C_1 | 3,227 of 10,769 (30%) | 15% |
| D_1 | 1,692 of 5,365 (32%) | 14% |

- **C_1:** the strain concentrates in both arms of the U and in the left half of the bottom, with
  dense red seams. These regions are crumpled or folded.
- **B_1:** the strain sits in clusters along the strip (around x = 0.1-0.15, 0.6-0.8, and
  0.9), where the strip also bends.
- **D_1:** the strain is spread evenly, with no regional pattern.

**Conclusion.** C and B have regional errors that a local method cannot leave. A regional repair
(re-embed a strained region from its trusted edges, attach it to its surroundings with a reflection
allowed, keep the move only if the official objective drops) targets them. Expect little gain on D.
