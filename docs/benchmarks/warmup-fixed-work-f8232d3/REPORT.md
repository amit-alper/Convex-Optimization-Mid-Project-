# Matched fixed-work warmup controls

All three arms used the reviewed initialization, the same archived GNC ladder, common stage caps, and matched lifting opportunities on B_1, C_1, and D_1. The 5- and 20-second labels identify the archived work profiles. The benchmark used a frozen clock throughout. [Harness and work-cap definitions](../../../experiments/team_integration/WARMUP_CONTROLS.md)

## Saved runs

| Run | Calls | Data | Source history |
| --- | ---: | --- | --- |
| Initial matched-work diagnostic | 18 | [Objectives and feasibility](initial/fixed-work.csv) · [Work caps](initial/work-caps.json) · [Frame records](initial/geometry/) | The saved checkout metadata records a working tree based on `e085f43`. The corresponding warmup harness was committed at `1b4e2ff`. |
| Balanced replay with attempted LM solve cap | 54 | [Objectives and feasibility](capped/fixed-work.csv) · [Work caps](capped/work-caps.json) · [Frame records](capped/geometry/) | The saved checkout metadata records a working tree based on `2dbfa5c`. The corresponding solve-cap fix was committed at `f8232d3`. |

All 72 calls returned finite objectives with zero raw constraint violation. Each arm occupied each position once per instance and profile in the capped replay. Every attempted solve count was within the common cap. The three repeats reproduced the initial final objectives exactly for every arm and case. [Frozen-clock and official order plans](plans/) · [Cap regression tests](../../../tests/test_warmup_controls_benchmark.py)

The table gives the final full-graph objective gain over the ordinary squared-loss warmup. Positive values favor the tested arm.

| Instance | Work profile | Trusted squared loss | Ordinary Huber |
| --- | ---: | ---: | ---: |
| B_1 | 5 s | +0.9952% | +0.6229% |
| B_1 | 20 s | +0.7343% | +0.6532% |
| C_1 | 5 s | +0.0286% | +0.3452% |
| C_1 | 20 s | +0.1961% | −0.0643% |
| D_1 | 5 s | −0.0563% | +0.2731% |
| D_1 | 20 s | +0.2157% | +0.0574% |

The early-trust snapshots preserve the earlier controlled-clock check at `e085f43` for the reviewed solver and both full early-trust variants. The reviewed route and both squared-loss control snapshots matched their references byte for byte. [Saved snapshots](early-trust-checks/) · [Early-trust check commands](../../../experiments/team_integration/TRUST_EARLY.md#pre-review-checks)

## Verify or reproduce

From this archive checkout, verify the saved numerical results, JSON frame records, and plans.

```sh
(cd docs/benchmarks/warmup-fixed-work-f8232d3 && sha256sum -c SHA256SUMS)
```

Use a detached worktree at `1b4e2ff` for the initial harness. Use this archive checkout, which inherits the source at `f8232d3`, for the capped rotation and its unit tests. Both implementations write fresh trace directories. See the harness notes for the thread limits, CPU pinning, and fixed-work command. [Warmup replay instructions](../../../experiments/team_integration/WARMUP_CONTROLS.md#fixed-work-comparison)

## Geometry backups

Each frame record identifies the saved coordinate array by `positions_key`. The 18 initial and 54 capped NPZ files are in two verified tar backups in Liam's local `results/team-research-backup/`, alongside the original run directories. The committed manifests give the SHA-256 of every NPZ and of each tar. Request a copy of the matching tar from Liam to inspect the exact saved geometry. [Bundle checksums](geometry-bundles.sha256) · [Initial NPZ checksums](initial/geometry-SHA256SUMS) · [Capped NPZ checksums](capped/geometry-SHA256SUMS)

```sh
# From the research checkout, set this to the directory with the two tar files.
archive=$(pwd)/docs/benchmarks/warmup-fixed-work-f8232d3
backup=$(pwd)/results/team-research-backup
(cd "$backup" && sha256sum -c "$archive/geometry-bundles.sha256")
recovered=$(mktemp -d)
tar -xf "$backup/warmup-controls-capped-geometry.tar" -C "$recovered"
(cd "$recovered" && sha256sum -c "$archive/capped/geometry-SHA256SUMS")
```
