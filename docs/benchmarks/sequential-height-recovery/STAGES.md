# Recovery stages for all nine trials

All objectives are multiplied by 1,000,000. **Before** is the incoming layout's score. **Reduced seed** is scored immediately after the indicated change and before optimization. **Optimized** is the best score reached within that stage. Stage time includes preparing and scoring the reduced seed. Optimizer calls count fused evaluations in lifted stages and separate objective evaluations during zero-height polishing. Each zero-height polish used the same number of gradient and score evaluations in this run. The 4D treatment's SVD invariance checks are in the [report](REPORT.md).

### B_1 simultaneous

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| h-half | 3.077696 | 4.713936 | 3.078923 | 498 | 0.978 |
| h-eighth | 3.078923 | 5.402522 | 3.176162 | 579 | 0.985 |
| zero | 3.176162 | 4.679213 | 3.703259 | 1408 | 2.992 |

### B_1 sequential

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| weak-half | 3.077696 | 3.639957 | 3.078021 | 219 | 0.386 |
| weak-eighth | 3.078021 | 3.875491 | 3.094764 | 229 | 0.394 |
| drop-to-3d | 3.094764 | 3.574302 | 3.200878 | 246 | 0.393 |
| h-half | 3.200878 | 4.383914 | 3.209140 | 258 | 0.394 |
| h-eighth | 3.209140 | 4.681706 | 3.343056 | 263 | 0.394 |
| zero | 3.343056 | 4.161621 | 3.671863 | 779 | 1.653 |

### B_1 reference

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| h-half | 3.235959 | 4.362706 | 3.234669 | 666 | 0.979 |
| h-eighth | 3.234669 | 4.635407 | 3.295733 | 655 | 0.984 |
| zero | 3.295733 | 4.206588 | 3.642172 | 921 | 1.924 |

### C_1 sequential

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| weak-half | 10.740381 | 12.534375 | 10.741862 | 140 | 0.386 |
| weak-eighth | 10.741862 | 13.301410 | 10.933734 | 137 | 0.395 |
| drop-to-3d | 10.933734 | 11.603996 | 11.161400 | 164 | 0.392 |
| h-half | 11.161400 | 14.287753 | 11.165714 | 164 | 0.396 |
| h-eighth | 11.165714 | 15.610338 | 11.761001 | 163 | 0.393 |
| zero | 11.761001 | 13.752265 | 12.680429 | 587 | 1.820 |

### C_1 reference

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| h-half | 11.260221 | 13.865038 | 11.260977 | 429 | 0.977 |
| h-eighth | 11.260977 | 15.238474 | 11.632804 | 429 | 0.986 |
| zero | 11.632804 | 13.900728 | 12.620674 | 698 | 2.214 |

### C_1 simultaneous

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| h-half | 10.740381 | 15.415389 | 10.739923 | 373 | 0.978 |
| h-eighth | 10.739923 | 17.772606 | 11.296271 | 368 | 0.985 |
| zero | 11.296271 | 15.007922 | 12.777969 | 656 | 2.094 |

### D_1 reference

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| h-half | 38.085942 | 45.382384 | 38.118356 | 553 | 0.801 |
| h-eighth | 38.118356 | 48.872844 | 40.654394 | 551 | 0.792 |
| zero | 40.654394 | 43.999241 | 42.728319 | 349 | 0.707 |

### D_1 simultaneous

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| h-half | 36.505127 | 48.182237 | 36.530650 | 599 | 0.979 |
| h-eighth | 36.530650 | 53.833277 | 39.882840 | 538 | 0.847 |
| zero | 39.882840 | 45.056291 | 42.818825 | 416 | 0.825 |

### D_1 sequential

| Stage | Before | Reduced seed | Optimized | Optimizer calls | Stage s |
| --- | ---: | ---: | ---: | ---: | ---: |
| weak-half | 36.505127 | 40.984627 | 36.521685 | 224 | 0.386 |
| weak-eighth | 36.521685 | 42.385915 | 37.473122 | 242 | 0.395 |
| drop-to-3d | 37.473122 | 38.377845 | 37.886109 | 270 | 0.394 |
| h-half | 37.886109 | 45.598531 | 37.969383 | 268 | 0.393 |
| h-eighth | 37.969383 | 49.288465 | 41.011042 | 268 | 0.394 |
| zero | 41.011042 | 43.898285 | 42.862723 | 403 | 0.829 |
