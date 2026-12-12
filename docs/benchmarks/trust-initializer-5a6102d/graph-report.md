# Measurement-graph report

Triangle tolerance 0 (relative slack). An edge is *flagged* when at least 0.5 of its triangles violate the triangle inequality. No ground truth is used.

## Connectivity

| Instance | Nodes | Edges | Anchors | Mean degree | Free nodes with degree <= q | Components | Max hops to anchor | Mean hops | Trilaterable from anchors | Trilaterable from seed triangle | Chain rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B_1 | 1500 | 11819 | 4 | 15.8 | 0 | 1 | 11 | 5.5 | 0.0% | 82.0% | 61 |

## Triangle inequality

| Instance | Triangles | Violated triangles | Edges in no triangle | Flagged edges | Largest component without flagged | Anchor-reachable without flagged | Trilaterable from seed without flagged | Chain rounds without flagged |
|---|---|---|---|---|---|---|---|---|
| B_1 | 38756 | 38.4% | 0.1% | 28.8% | 99.9% | 99.9% | 77.7% | 84 |
