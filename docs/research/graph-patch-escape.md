# Graph-patch escape experiment

Archived from `feature/patch-escape` at `1dccebc`. The reproduction commands refer to that experiment checkout and its saved inputs.

This standalone comparison starts from one saved, converged incumbent per instance. The continued arm calls the reviewed L-BFGS-B optimizer once. The other arms screen one neighborhood of the same original incumbent, then polish up to six candidates with the same L-BFGS-B implementation. Each trial keeps the best official feasible score seen across the incumbent, raw proposals, and polishing.

## Protocol

- A trial scans up to 60 anchor-free BFS patches. It cycles through targets of 8, 32, and 128 sensors, capped by the free-node count and the reachable free component. It takes half the seeds uniformly from all free sensors and half from the highest quartile by median absolute incident residual.
- The rigid moves reflect across the principal component line through the external attachment centroid or rotate by ±60° about that centroid. Each rigid score recomputes only edges crossing the patch boundary, including edges to anchors. A reflection requires variation among the external attachments.
- Each random control uses the same template, support size, and RMS displacement with uniformly sampled free nodes and independent Gaussian displacement directions. Its exact score includes every edge incident to its support, including edges with both ends moved. Both arms reject out-of-box moves.
- The shortlist favors low raw objective, first tries to cover each size, and caps pairwise support Jaccard overlap at 0.55. It admits uphill moves. Candidates split the remaining wall time, with unused time passing to later candidates. The trial clock includes model setup, generation, screening, and every polish. Result validation and file writing happen after the timed run.
- The 1.5 s and 10 s trials ran sequentially on logical CPU 2 with one math-library thread. The stochastic arms used seeds 0, 1, and 2. Each deterministic control ran once per instance and budget.

## Results

Graph patches did not demonstrate a consistent advantage over unstructured perturbations in this experiment.

All 56 trials returned within their wall-clock budgets. Continued L-BFGS-B returned the saved objective in every case in 0.001–0.018 s. A_1 retained its incumbent in all three arms. The table shows objective reduction from the incumbent in percent, with median and seed range. Time is the median of the three runs for each stochastic arm.

| Instance | Budget | Unstructured gain, median [min, max] | Graph-patch gain, median [min, max] | Median runtime, unstructured / graph-patch |
|---|---:|---:|---:|---:|
| A_1 | 1.5 s | 0 | 0 | 0.103 / 0.109 s |
| A_1 | 10 s | 0 | 0 | 0.102 / 0.108 s |
| B_1 | 1.5 s | 0.00935 [0.00005, 0.05819] | 0.04593 [0.00747, 0.05059] | 1.479 / 1.478 s |
| B_1 | 10 s | 0.04738 [0.00939, 0.05901] | 0.05064 [0.00770, 0.05209] | 2.995 / 4.468 s |
| C_1 | 1.5 s | 0.00820 [0.00472, 0.01569] | 0.00804 [0.00630, 0.04396] | 1.479 / 1.478 s |
| C_1 | 10 s | 0.01483 [0.00566, 0.01585] | 0.01732 [0.00643, 0.05653] | 3.942 / 7.450 s |
| D_1 | 1.5 s | 0.02451 [0.01464, 0.08598] | 0.00629 [0.00152, 0.04350] | 1.478 / 1.480 s |
| D_1 | 10 s | 0.02454 [0.01485, 0.11912] | 0.04315 [0.00634, 0.04355] | 3.087 / 3.832 s |

The graph arm scored strictly lower in 7 of 18 matched Huber comparisons and strictly higher in 11. Applying the course’s 0.01% relative tolerance gives 5 wins, 8 ties, and 5 losses. Each pair shares instance, budget, and seed. These comparisons use final retained objectives from the [archived trial table](graph-patch-trials.csv). Its strongest relative case was C_1, where a −60° rotation of eight nodes improved the objective by 0.05653% after polishing, from `1.279567215915e-5` to `1.278843898789e-5`. The best unstructured C_1 run improved it by 0.01585%. Unstructured perturbations produced the largest gain overall, 0.11912% on D_1.

The proposal pools were identical across the two budgets for each seed. The counts below combine the three seeds at either budget. The rejection rate counts moves outside the box. Every attempt in the measured runs was either feasible or outside the box.

| Instance | Unstructured feasible / attempts | Unstructured box rejection | Graph-patch feasible / attempts | Graph-patch box rejection |
|---|---:|---:|---:|---:|
| A_1 | 32 / 540 | 94.1% | 192 / 540 | 64.4% |
| B_1 | 372 / 540 | 31.1% | 539 / 540 | 0.2% |
| C_1 | 265 / 540 | 50.9% | 498 / 540 | 7.8% |
| D_1 | 246 / 540 | 54.4% | 471 / 540 | 12.8% |

Across both budgets, none of the 5,230 feasible raw moves beat the incumbent. Every shortlisted move started uphill. The median penalty of the best raw move was 0.161–0.240% for rigid patches on B_1, C_1, and D_1, and 0.489–0.858% for unstructured moves. The success counts below require a polished improvement greater than `max(1e-15, 1e-9 × incumbent objective)`. Material gains exceed the course's 0.01% relative threshold.

| Instance | Budget | Unstructured successful / material | Graph-patch successful / material |
|---|---:|---:|---:|
| A_1 | Either | 0 / 0 | 0 / 0 |
| B_1 | 1.5 s | 6 / 2 | 3 / 2 |
| B_1 | 10 s | 11 / 3 | 6 / 3 |
| C_1 | 1.5 s | 8 / 1 | 7 / 3 |
| C_1 | 10 s | 12 / 2 | 8 / 4 |
| D_1 | 1.5 s | 8 / 3 | 4 / 2 |
| D_1 | 10 s | 9 / 4 | 5 / 3 |

Each cell covers 18 polished proposals. Across the Huber runs, the unstructured arm had 12 of 18 trials with at least one material gain and the graph arm had 10 of 18. Generation and screening took 61–85 ms per graph trial and 74–104 ms per unstructured trial on those instances. The attempted moves matched exactly in support size and RMS. Rejection and shortlisting changed the mix that reached polishing, where 18 graph candidates and six unstructured candidates moved 128 nodes. Median polished-candidate RMS displacements were 0.0299 and 0.0205, respectively.

Before benchmarking, the boundary scorer matched full objective differences to within `1e-15` for all three rigid moves under squared and Huber losses, including boundary edges to anchors. The full 72-test suite passed. A separate rescore with the course objective matched every saved winner's logged score and verified feasibility.

## Reproduce

From the repository root with the project's `.venv` and requirements installed:

```bash
source experiments/polish/lbfgsb_polish/environment.sh
output=results/patch-escape-repeat
run_python -m unittest discover -s tests -p test_patch_escape.py -v
run_python -m experiments.patch_escape.capture_incumbents "$output/incumbents"
run_python -m experiments.patch_escape.benchmark "$output/incumbents" "$output"
```

For the measured B_1, C_1, and D_1 incumbents, the capture command used `--handoffs results/optimizer-experiments-3153ccd/starts` to reuse the previous experiment's saved handoffs. A_1 used the reviewed 20 s solver. All four then met the projected-gradient tolerance after a reviewed L-BFGS-B pass. The command above generates all four incumbents directly from the reviewed solver.

The ignored output directory contains `trials.csv`, the matched raw moves in `proposals.csv`, the official raw and polished scores in `polishes.csv`, and the retained positions for each trial.
