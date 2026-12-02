| model | group | enc | hand IoU | P | R | OB IoU | area pred/hand | bldg pred/hand | best-thr IoU (oracle) |
|---|---|---|---|---|---|---|---|---|---|
| r34_c0_shift | weak-sup OB shifted | resnet34 | 0.666 | 0.758 | 0.846 | 0.591 | 1.12 | 1627/2753 | 0.670 @ 0.3 |
| r34_c0_shift_s43 | weak-sup OB shifted | resnet34 | 0.663 | 0.755 | 0.844 | 0.594 | 1.12 | 1693/2753 | 0.666 @ 0.3 |
| r34_c0_shift_s44 | weak-sup OB shifted | resnet34 | 0.660 | 0.756 | 0.840 | 0.595 | 1.11 | 1642/2753 | 0.665 @ 0.3 |
| mitb2_c0_shift | weak-sup OB shifted | mit_b2 | 0.659 | 0.757 | 0.835 | 0.602 | 1.10 | 1609/2753 | 0.666 @ 0.3 |
| r34_c075_shift | weak-sup OB shifted | resnet34 | 0.652 | 0.788 | 0.791 | 0.607 | 1.00 | 1899/2753 | 0.668 @ 0.3 |
| ws_r34_labelqty_c0 | weak-sup OB | resnet34 | 0.622 | 0.726 | 0.813 | 0.635 | 1.12 | 1651/2753 | 0.629 @ 0.3 |
| open_buildings | reference | - | 0.501 | 0.733 | 0.614 | 1.000 | 0.84 | 3260/2753 | 0.501 @ 0.5 |
| af_R_last | annotation-free | resnet34 | 0.314 | 0.734 | 0.354 | 0.283 | 0.48 | 2180/2753 | 0.373 @ 0.3 |
| af_duda_last | annotation-free | resnet34 | 0.268 | 0.682 | 0.307 | 0.250 | 0.45 | 1462/2753 | 0.283 @ 0.3 |
| airs_seed | airs-only | resnet34 | 0.149 | 0.755 | 0.157 | 0.135 | 0.21 | 1137/2753 | 0.169 @ 0.3 |
