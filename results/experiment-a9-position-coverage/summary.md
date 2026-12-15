# A9 — Position-aware J-Space coverage

Exploratory reuse of A8 data. The protected final test was not accessed.

Primary pooled-minus-image/prediction error difference: -0.009155705683536016; 95% photo-bootstrap interval [-0.009768360105962031, -0.008586474661500901].

Predeclared substantial coverage progress: False.

| Method | Relative error | Retained energy |
|---|---:|---:|
| svd | 0.7086867498919996 | 0.49529900147002354 |
| ordinary | 0.9829713202970183 | 0.033749321261995674 |
| original_jspace | 0.9613848483939672 | 0.07567264456504853 |
| pooled_pooled | 0.9608449247763096 | 0.07670958329844693 |
| image_pooled | 0.9605454155773583 | 0.07728742711848884 |
| pooled_prediction | 0.9801987295682817 | 0.03919126571621207 |
| image_prediction | 0.9700006304598455 | 0.05907365389635572 |

| Condition | Restored pairs | Eligible pairs | Eligible-photo mean |
|---|---:|---:|---:|
| clean | 9 | 9 | 1 |
| masked | 0 | 9 | 0 |
| sham | 0 | 9 | 0 |
| native | 7 | 9 | 0.75 |
| svd_k25 | 6 | 9 | 0.6875 |
| ordinary_k25 | 0 | 9 | 0 |
| random_k25 | 0 | 9 | 0 |
| original_jspace_k25 | 6 | 9 | 0.6875 |
| pooled_pooled_k25 | 5 | 9 | 0.5 |
| image_pooled_k25 | 2 | 9 | 0.25 |
| pooled_prediction_k25 | 0 | 9 | 0 |
| image_prediction_k25 | 5 | 9 | 0.5 |

Eligible photos by class: {'lamp broken': 2, 'dent': 0, 'scratch': 6}. Zero eligibility is not an estimate of zero recovery.

All raw archives, tensors, generations, and scientific computation remain on Chameleon. Numerical replay is not a fresh CPU model forward pass.
