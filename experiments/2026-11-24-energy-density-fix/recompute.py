#!/usr/bin/env python
"""Recompute the Jaipur rooftop energy range with a realistic PV power density.

Pure arithmetic on numbers already measured, no GPU or checkpoint needed:
  roof_raw   53.307 km2   r34_c0_shift roof model, threshold 0.4, all 9,072 crops
                          (experiments/2026-11-20-solar-with-negatives/existing_pv_final_s2.6.json)
  area bias  1.21 calib / 1.07 test   predicted roof area / hand-labelled roof area
  panels     0.444 km2 (scale 2.6) or 0.282 km2 (scale 3.4) of existing panels on roofs
  PVOUT      1630 kWh/kWp/yr (Global Solar Atlas), rooftop derate 0.95

What changed: capacity used to be usable_m2 * 0.20 kWp/m2 (5 m2 per kWp, i.e. modules
covering all usable roof). MNRE and PIB guidance is 10-12 m2 of shadow-free roof per kWp,
which includes row spacing and walkways. Existing panels are subtracted as capacity
(panel module area * 0.20), which is already a module-only figure.

Run:  python experiments/2026-11-24-energy-density-fix/recompute.py
"""
import json
import os

ROOF_RAW_KM2 = 53.30731751805601
BIAS = {"calib": 1.21, "test": 1.07}
PANEL_KM2 = {"scale2.6": 0.4438219629200001, "scale3.4": 0.282}
ETA = 0.20
PVOUT, DERATE = 1630.0, 0.95
K_USABLE = [0.60, 0.50, 0.33, 0.30]
M2_PER_KWP = [5.0, 10.0, 12.0]   # 5.0 = the old (wrong) assumption, kept for comparison


def run(k, m2kwp, bias, panel_km2):
    roof_km2 = ROOF_RAW_KM2 / bias
    usable_m2 = roof_km2 * 1e6 * k
    gross_kwp = usable_m2 / m2kwp
    existing_kwp = panel_km2 * 1e6 * ETA
    net_kwp = gross_kwp - existing_kwp
    return {
        "k_usable": k, "m2_per_kwp": m2kwp, "bias": bias,
        "roof_km2": round(roof_km2, 2),
        "usable_km2": round(usable_m2 / 1e6, 2),
        "gross_GWp": round(gross_kwp / 1e6, 3),
        "existing_MWp": round(existing_kwp / 1e3, 1),
        "net_GWp": round(net_kwp / 1e6, 3),
        "net_TWh": round(net_kwp * PVOUT * DERATE / 1e9, 2),
    }


def main():
    rows = []
    for k in K_USABLE:
        for m in M2_PER_KWP:
            for bname, b in BIAS.items():
                r = run(k, m, b, PANEL_KM2["scale2.6"])
                r["bias_half"] = bname
                rows.append(r)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "energy_recomputed.json")
    json.dump({"inputs": {"roof_raw_km2": ROOF_RAW_KM2, "bias": BIAS, "panel_km2": PANEL_KM2,
                          "eta_existing": ETA, "pvout": PVOUT, "derate": DERATE},
               "rows": rows}, open(out, "w"), indent=1)

    print(f"{'k_usable':>8} {'m2/kWp':>7} {'bias':>6} {'usable km2':>11} {'net GWp':>8} {'TWh/yr':>7}")
    for r in rows:
        tag = "  <- OLD" if r["m2_per_kwp"] == 5.0 and r["k_usable"] == 0.60 else ""
        print(f"{r['k_usable']:>8.2f} {r['m2_per_kwp']:>7.1f} {r['bias_half']:>6} "
              f"{r['usable_km2']:>11.1f} {r['net_GWp']:>8.2f} {r['net_TWh']:>7.2f}{tag}")

    new = [r for r in rows if r["m2_per_kwp"] in (10.0, 12.0)]
    lo = min(new, key=lambda r: r["net_GWp"])
    hi = max(new, key=lambda r: r["net_GWp"])
    print(f"\nrealistic density (10-12 m2/kWp), k 0.30-0.60: "
          f"{lo['net_GWp']:.2f}-{hi['net_GWp']:.2f} GWp, {lo['net_TWh']:.1f}-{hi['net_TWh']:.1f} TWh/yr")
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
