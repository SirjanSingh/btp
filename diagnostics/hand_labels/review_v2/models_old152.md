| model | group | enc | hand IoU | P | R | OB IoU | area pred/hand | bldg pred/hand | best-thr IoU (oracle) |
|---|---|---|---|---|---|---|---|---|---|
| r34_c0_shift | weak-sup OB shifted | resnet34 | 0.675 | 0.773 | 0.842 | 0.591 | 1.09 | 1335/2191 | 0.681 @ 0.3 |
| r34_c0_shift_s43 | weak-sup OB shifted | resnet34 | 0.671 | 0.769 | 0.840 | 0.596 | 1.09 | 1399/2191 | 0.676 @ 0.3 |
| r34_c0_shift_s44 | weak-sup OB shifted | resnet34 | 0.668 | 0.771 | 0.834 | 0.597 | 1.08 | 1349/2191 | 0.675 @ 0.3 |
| mitb2_c0_shift | weak-sup OB shifted | mit_b2 | 0.668 | 0.773 | 0.831 | 0.603 | 1.07 | 1344/2191 | 0.677 @ 0.3 |
| r34_c075_shift | weak-sup OB shifted | resnet34 | 0.658 | 0.800 | 0.787 | 0.606 | 0.98 | 1552/2191 | 0.677 @ 0.3 |
| ws_r34_labelqty_c0 | weak-sup OB | resnet34 | 0.632 | 0.741 | 0.810 | 0.636 | 1.09 | 1346/2191 | 0.640 @ 0.3 |
| open_buildings | reference | - | 0.504 | 0.744 | 0.609 | 1.000 | 0.82 | 2701/2191 | 0.504 @ 0.5 |
| af_R_last | annotation-free | resnet34 | 0.317 | 0.766 | 0.351 | 0.286 | 0.46 | 1780/2191 | 0.379 @ 0.3 |
| af_duda_last | annotation-free | resnet34 | 0.274 | 0.709 | 0.309 | 0.255 | 0.44 | 1174/2191 | 0.289 @ 0.3 |
| airs_seed | airs-only | resnet34 | 0.154 | 0.799 | 0.160 | 0.139 | 0.20 | 942/2191 | 0.174 @ 0.3 |
