#!/usr/bin/env python
"""Energy range from the self-trained CrossEarth roof map (thr 0.50, TTA8) over the 9,072 crops.
Roof area is divided by the hand-measured area bias of the SAME model, from `subsets_187_output.txt`
(calib / test halves). Existing panels (ResNet34 solar model, scale 2.6 main, 3.4 cross-check) are
subtracted as capacity. Capacity = usable roof / m2_per_kwp (MNRE 10, PIB 10-12). PVOUT 1630 x 0.95.
"""
import json
ROOF = 52.907624727972006                               # km2 raw, CE self-trained + TTA8, thr 0.5
PV = {"s2.6": 0.46760772441600007, "s3.4": 0.29350756274000006}   # panel-on-roof km2
BIAS = {"ALL152 (old)": (1.22, 1.07), "ALL187": (1.25, 1.09), "BEST (keep, 166)": (1.17, 1.07),
        "USABLE (keep+maybe, 180)": (1.19, 1.08)}
PVOUT, DER, ETA = 1630.0, 0.95, 0.20
def net(k, m, b, pv):
    gross = ROOF / b * 1e6 * k / m / 1e6                # GWp
    return gross - pv * 1e6 * ETA / 1e6                 # GWp, existing panels subtracted
rows = []
print(f"{'bias set':26s} {'k':>5} {'m2/kWp':>6} {'roof km2':>9} {'GWp (calib..test)':>18} {'TWh (calib..test)':>18}")
for name, (bc, bt) in BIAS.items():
    for k in (0.60, 0.50, 0.33, 0.30):
        for m in (10.0, 12.0):
            g = [net(k, m, b, PV["s2.6"]) for b in (bc, bt)]
            t = [x * PVOUT * DER / 1e3 for x in g]
            rows.append(dict(bias_set=name, k=k, m2_per_kwp=m, roof_km2=[ROOF / bc, ROOF / bt], GWp=g, TWh=t))
            if k in (0.60, 0.30):
                print(f"{name:26s} {k:>5.2f} {m:>6.0f} {ROOF/bc:>4.1f}-{ROOF/bt:<4.1f} {g[0]:>8.2f} .. {g[1]:<6.2f} {t[0]:>8.2f} .. {t[1]:<6.2f}")
print("existing PV, MWp:", {s: round(v * 1e6 * ETA / 1e3, 1) for s, v in PV.items()})
json.dump(rows, open("energy_ce_recomputed.json", "w"), indent=1)
