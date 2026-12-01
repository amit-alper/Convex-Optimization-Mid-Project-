# Interactive optimization viewers

The versioned offline bundle is **`optimization-viewers-v1.zip`** (42.5 MiB). Once the asset is published, open the repository’s **Releases** page and select **`optimization-viewers-v1`**. For pre-release review, request the prepared archive from a maintainer. Extract it and open any of the standalone HTML files in a browser. Each file embeds its snapshots and playback code and works offline.

| Start with | What to look for |
| --- | --- |
| `B_1-5s-comparison.html` | Compare original GNC-v5, GNC-v5 with L-BFGS-B, and short lifting at the same budget. |
| `C_1-5s-comparison.html` | Rotate the 3D view and watch the transition from lifted distance loss to the official planar objective. |
| `D_1-second-lift.html` or `B_3-second-lift.html` | Jump to **Attempt 2 · Curvature analysis** to see a second lift from the first attempt’s improved planar point. |
| `C_1-20s-comparison.html` | See a second attempt that runs through recovery and keeps the first planar result. |

The archive includes the three-solver comparisons at 5 and 20 seconds for B_1, C_1 and D_1, comparisons of the combined solver’s short and long routes for B_1, B_3, C_1 and D_1, and two dedicated second-lift viewers. The [viewer manifest](viewers.csv) lists the 12 HTML files under `viewer_file`, with paths relative to the extraction directory. `trace_sources` identifies the archived NPZ recordings used to produce each HTML file. The ZIP contains the standalone HTML files.

To verify the bundle on Linux or WSL, copy the tracked [SHA256SUMS](SHA256SUMS) beside the ZIP and run `sha256sum -c SHA256SUMS` in that directory. In PowerShell, compare `(Get-FileHash .\optimization-viewers-v1.zip -Algorithm SHA256).Hash` with the digest in the checksum file.

## Playback and keyboard controls

| Action | Control |
| --- | --- |
| Play or pause | Click **Play** or **Pause**. When the button has focus, use **Enter** or **Space**. |
| Step between recorded times | Click **Previous** or **Next**, or press **Left Arrow** or **Right Arrow** with focus off the slider, menus, and 3D canvas. |
| Seek or jump to a stage | Move the elapsed-time slider or choose **Jump to stage**. Use **Tab** to reach the controls and the arrow keys to operate the slider and menus. |
| Select a lifted trajectory | In comparisons with two lifted trajectories, choose **Trajectory** to switch the run shown in the 3D panel. |
| Rotate or reset the view | Drag the 3D scene, or focus its canvas with **Tab** and use **Left/Right Arrow** to orbit and **Up/Down Arrow** to tilt. Use **Reset view** to restore the starting angle. |

Stepping and seeking synchronize the graphs and coordinate views on a shared elapsed-time axis. The historical 3D curve stays visible during planar stages. Its active marker appears only while a 3D frame is displayed. An attempt’s curvature starting frame and retained output are planar and show the official objective. Recovery candidates have their own planar label. Frames with height show the lifted 3D distance loss.

## Recorded stage transitions

These are saved snapshot times in seconds from the start of each solver call. A range spans the first and last saved frames for that stage. Transitions between saved frames can have gaps. The [algorithm overview](../ALGORITHM_OVERVIEW.md#6-the-critical-step-how-do-we-return-to-the-plane) includes a figure made from five of these C_1 frames.

| C_1 at 20 seconds | Attempt 1 (s) | Attempt 2 (s) |
| --- | ---: | ---: |
| Curvature analysis from the planar incumbent | 6.571 | 14.327 |
| Bounded 3D lift | 6.623–10.129 | 14.375–16.063 |
| Height bound `h/2` | 10.130–11.408 | 16.065–16.243 |
| Height bound `h/8` | 11.409–12.693 | 16.245–16.426 |
| Planar recovery candidates | 12.695–14.323 | 16.428–16.979 |
| Retained planar point | 14.325 | 16.980 |

| Recorded second attempt | Curvature start (s) | Retained planar point (s) | Official planar improvement from attempt entry |
| --- | ---: | ---: | ---: |
| B_1 | 14.785 | 16.980 | 0.652% |
| B_3 | 11.122 | 16.396 | 0.891% |
| C_1 | 14.327 | 16.980 | 0.000% (kept the incumbent) |
| D_1 | 7.433 | 10.996 | 0.172% |

The archive contains the HTML viewers verified at playback revision `1029ce5`. Its 20 diagnostic runs were recorded at `d2540fb` from the combined solver based on `4f3fc51`, before deadline hardening. The [trace manifest](traces.csv) identifies the saved NPZ inputs, and the [attempt manifest](attempts.csv) lists frame counts, objectives, and outcomes. Recording the snapshots uses part of the time budget. Use the uninstrumented [final benchmark](../benchmarks/final-4944b15/REPORT.md) for official scores and runtimes.

To regenerate the overview’s two illustrations, run `python -B docs/figures/plot_lifting_figures.py` from the repository root with the project environment active. The script uses the geometry in the overview and the [five saved C_1 frames](../figures/c1-lifting-frames.npz).

## Release asset preparation

After publication is approved and the reviewed documentation commit is available on GitHub, draft a release with the tag `optimization-viewers-v1` targeting that commit. Attach `optimization-viewers-v1.zip` and `SHA256SUMS`. Verify the downloaded asset against the tracked checksum. Use the download link shown by GitHub once the asset is uploaded. The documentation keeps the guide, manifests, and checksum in Git. [GitHub release instructions](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)

[Algorithm overview](../ALGORITHM_OVERVIEW.md) · [Developer guide](../../README.md#quick-start)
