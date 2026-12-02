#!/usr/bin/env python
"""Energy from the ResNet-34 student city pass (student_energy_s{0,1,2}.json) with the same formulas as
experiments/2026-11-25-hand-review-subsets/recompute_energy_ce.py:
  GWp  = roof_raw_km2 / area_bias * k_usable / m2_per_kWp  -  panels_on_roof_km2 * 0.20   (km2 -> m2 -> kWp -> GWp cancel)
  TWh  = GWp * 1630 * 0.95 / 1000
bias range = calib-half .. test-half predicted/hand area ratio of the SAME model on the 166 best crops.
A second, step-by-step computation (m2 -> kW -> kWh) is asserted equal to the first."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PVOUT, DER, ETA, GSD = 1630.0, 0.95, 0.20, 0.266
CE = dict(roof=52.907624727972006, pv26=0.46760772441600007, bias=(1.17, 1.07))   # self-trained CrossEarth, from recompute_energy_ce.py


def gwp(roof_km2, bias, k, m, pv_km2):
    return roof_km2 / bias * k / m - pv_km2 * ETA


def gwp_check(roof_km2, bias, k, m, pv_km2):                 # independent route in m2 and kW
    roof_m2 = roof_km2 * 1e6 / bias
    usable_m2 = roof_m2 * k
    kwp = usable_m2 / m
    kwp -= pv_km2 * 1e6 * ETA                                   # existing panels, 0.20 kW per m2
    return kwp / 1e6


def twh(g):
    return g * PVOUT * DER / 1e3


def twh_check(g):
    kwp = g * 1e6
    kwh = kwp * PVOUT * DER
    return kwh / 1e9


res = dict(seeds={}, ce_reference={})
for s in (0, 1, 2):
    d = json.load(open(os.path.join(HERE, "dgx", f"student_energy_s{s}.json")))
    c, h = d["city"], d["hand"]["tta8"]
    roof, pv = c["roof_km2_tta8"], c["panel_on_roof_km2_s2_6"]
    bias = (h["area_ratio_calib"], h["area_ratio_test"])
    rows = {}
    for k in (0.60, 0.50, 0.33, 0.30):
        for m in (10.0, 12.0):
            g = [gwp(roof, b, k, m, pv) for b in bias]
            gc = [gwp_check(roof, b, k, m, pv) for b in bias]
            t = [twh(x) for x in g]
            assert all(abs(a - b) < 1e-12 for a, b in zip(g, gc)) and all(abs(twh(x) - twh_check(x)) < 1e-12 for x in g)
            rows[f"k{k:.2f}_m{m:.0f}"] = dict(k=k, m2_per_kwp=m, GWp=g, TWh=t)
    res["seeds"][s] = dict(thr_tta8=c["thr_tta8"], roof_km2_tta8=roof, roof_km2_plain=c["roof_km2_plain"],
                           panel_on_roof_km2_s2_6=pv, panel_on_roof_km2_s3_4=c["panel_on_roof_km2_s3_4"],
                           bias_calib_test=bias, hand_calib_test_iou=(h["calib_iou"], h["test_iou"]), rows=rows)
mean = {}
for key in res["seeds"][0]["rows"]:
    mean[key] = dict(GWp=[sum(res["seeds"][s]["rows"][key]["GWp"][i] for s in (0, 1, 2)) / 3 for i in (0, 1)],
                     TWh=[sum(res["seeds"][s]["rows"][key]["TWh"][i] for s in (0, 1, 2)) / 3 for i in (0, 1)])
res["mean_of_seeds"] = mean
res["mean_roof_km2"] = sum(res["seeds"][s]["roof_km2_tta8"] for s in (0, 1, 2)) / 3
ce = {}
for k in (0.60, 0.50, 0.33, 0.30):
    for m in (10.0, 12.0):
        g = [gwp(CE["roof"], b, k, m, CE["pv26"]) for b in CE["bias"]]
        ce[f"k{k:.2f}_m{m:.0f}"] = dict(GWp=g, TWh=[twh(x) for x in g])
res["ce_reference"] = ce
px = 1000
w = dict(roof_px=px, roof_m2=px * GSD ** 2, usable_m2_k050=px * GSD ** 2 * 0.5, kWp_at_10m2=px * GSD ** 2 * 0.5 / 10,
         kWh_per_kWp=PVOUT * DER, MWh_per_year=px * GSD ** 2 * 0.5 / 10 * PVOUT * DER / 1e3)
res["worked_example"] = w
# Existing PV (panels detected by the BDAPPV+negatives model, intersected with the STUDENT's roofs).
# Capacity on a module-area basis: 0.20 kW per m2 of panel (eta 0.20 at 1 kW/m2 STC). Lower bound.
ex = {}
for sc, key in (("2.6", "panel_on_roof_km2_s2_6"), ("3.4", "panel_on_roof_km2_s3_4")):
    km2 = [json.load(open(os.path.join(HERE, "dgx", f"student_energy_s{s}.json")))["city"][key] for s in (0, 1, 2)]
    a = sum(km2) / 3
    mwp = a * 1e6 * ETA / 1e3
    assert abs(mwp - a * 200) < 1e-9                      # check: 1 km2 of modules = 200 MWp at eta 0.20
    gwh = mwp * PVOUT * DER / 1e3
    assert abs(gwh / 1e3 - twh(mwp / 1e3)) < 1e-12
    ex[sc] = dict(panel_on_roof_km2_per_seed=km2, panel_on_roof_km2=a, MWp=mwp, GWh_per_year=gwh)
off = json.load(open(os.path.join(HERE, "dgx", "student_energy_s0.json")))["city"]
ex["off_roof_km2_s2_6"] = off["panel_km2_all_s2_6"] - off["panel_on_roof_km2_s2_6"]
ex["mean_roof_km2"] = res["mean_roof_km2"]
ex["share_of_raw_roof"] = {sc: ex[sc]["panel_on_roof_km2"] / res["mean_roof_km2"] for sc in ("2.6", "3.4")}
c = mean["k0.50_m10"]
ex["central_k050_m10"] = dict(remaining_GWp=c["GWp"], remaining_TWh=c["TWh"],
                              gross_GWp=[g + ex["2.6"]["MWp"] / 1e3 for g in c["GWp"]],
                              gross_TWh=[twh(g + ex["2.6"]["MWp"] / 1e3) for g in c["GWp"]],
                              existing_share_of_gross=[ex["2.6"]["MWp"] / 1e3 / (g + ex["2.6"]["MWp"] / 1e3) for g in c["GWp"]])
res["existing_pv"] = ex
print("existing PV:", {sc: (round(ex[sc]["panel_on_roof_km2"], 3), round(ex[sc]["MWp"], 1), round(ex[sc]["GWh_per_year"], 1)) for sc in ("2.6", "3.4")},
      "off-roof km2", round(ex["off_roof_km2_s2_6"], 3), "share of roof", {k: round(v * 100, 2) for k, v in ex["share_of_raw_roof"].items()})
print("central k0.50 m10: remaining", [round(x, 2) for x in c["GWp"]], "gross", [round(x, 2) for x in ex["central_k050_m10"]["gross_GWp"]],
      "existing share %", [round(x * 100, 1) for x in ex["central_k050_m10"]["existing_share_of_gross"]])
json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)

f = lambda a: f"{a[0]:.2f} to {a[1]:.2f}"
print("raw roof km2 (TTA8):", {s: round(res['seeds'][s]['roof_km2_tta8'], 2) for s in (0, 1, 2)}, "mean", round(res["mean_roof_km2"], 2))
print("bias calib/test:", {s: tuple(round(x, 3) for x in res['seeds'][s]['bias_calib_test']) for s in (0, 1, 2)})
print("panels s2.6 on roof km2:", {s: round(res['seeds'][s]['panel_on_roof_km2_s2_6'], 3) for s in (0, 1, 2)})
for key in ("k0.50_m10", "k0.60_m10", "k0.33_m10", "k0.30_m10", "k0.50_m12", "k0.30_m12"):
    line = f"{key:10s} " + " | ".join(f"s{s}: {f(res['seeds'][s]['rows'][key]['GWp'])} GWp {f(res['seeds'][s]['rows'][key]['TWh'])} TWh" for s in (0, 1, 2))
    print(line)
    print(f"{'':10s} mean: {f(mean[key]['GWp'])} GWp {f(mean[key]['TWh'])} TWh   | CE: {f(ce[key]['GWp'])} GWp {f(ce[key]['TWh'])} TWh")
print("worked example:", {k: round(v, 3) for k, v in w.items()})
