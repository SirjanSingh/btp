| model | group | enc | hand IoU | P | R | OB IoU | area pred/hand | bldg pred/hand | best-thr IoU (oracle) |
|---|---|---|---|---|---|---|---|---|---|
| r34_c0_shift | weak-sup OB shifted | resnet34 | 0.689 | 0.791 | 0.843 | 0.603 | 1.07 | 1414/2374 | 0.696 @ 0.3 |
| r34_c0_shift_s43 | weak-sup OB shifted | resnet34 | 0.685 | 0.787 | 0.841 | 0.607 | 1.07 | 1463/2374 | 0.691 @ 0.3 |
| r34_c0_shift_s44 | weak-sup OB shifted | resnet34 | 0.683 | 0.789 | 0.836 | 0.609 | 1.06 | 1427/2374 | 0.690 @ 0.3 |
| mitb2_c0_shift | weak-sup OB shifted | mit_b2 | 0.681 | 0.790 | 0.831 | 0.615 | 1.05 | 1393/2374 | 0.691 @ 0.3 |
| r34_c075_shift | weak-sup OB shifted | resnet34 | 0.670 | 0.810 | 0.794 | 0.616 | 0.98 | 1531/2374 | 0.688 @ 0.3 |
| ws_r34_labelqty_c0 | weak-sup OB | resnet34 | 0.643 | 0.757 | 0.810 | 0.649 | 1.07 | 1434/2374 | 0.652 @ 0.3 |
| open_buildings | reference | - | 0.514 | 0.755 | 0.617 | 1.000 | 0.82 | 2678/2374 | 0.514 @ 0.5 |
| af_R_last | annotation-free | resnet34 | 0.328 | 0.756 | 0.367 | 0.298 | 0.48 | 1903/2374 | 0.390 @ 0.3 |
| af_duda_last | annotation-free | resnet34 | 0.278 | 0.711 | 0.314 | 0.261 | 0.44 | 1268/2374 | 0.294 @ 0.3 |
| airs_seed | airs-only | resnet34 | 0.155 | 0.782 | 0.162 | 0.142 | 0.21 | 1019/2374 | 0.175 @ 0.3 |
