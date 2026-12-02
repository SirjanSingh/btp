# 2026-11-25-student-energy: Jaipur energy with the ResNet-34 student (3 seeds)

Re-does the energy estimate with the AIRS-initialised ResNet-34 U-Net student (trained 6 epochs on CrossEarth A2S soft maps,
`checkpoints_st/student_a2s_soft{,_s1,_s2}.pth`) instead of self-trained CrossEarth. No Jaipur label of any kind is used for training.

| File | What |
|---|---|
| `student_energy_city.py` | DGX script (copy also at `~/btp/scripts/`). Per seed: threshold from the calib half of the 166 best hand crops, then 8-way TTA over all 9,072 city crops, accumulating roof pixels and panel-on-roof pixels in memory (no maps written). |
| `dgx/student_energy_s{0,1,2}.json` | raw per-seed output |
| `compute_energy.py` | energy table; asserts a second, step-by-step (m2 -> kW -> kWh) route gives identical numbers |
| `results.json` | everything below, plus the self-trained CrossEarth reference computed with the same formulas |

Run on DGX GPUs 0, 3, 7 (`Device: cuda`), about 9 min per seed. Nothing large was written on the DGX (three JSONs of about 900 bytes).

## Step 1: hand check on the 166 best crops (reproduces the repo)
Threshold = max pooled calib IoU over 0.15..0.70 step 0.05; IoU pooled per half.

| Seed | TTA thr | calib / test IoU (TTA) | plain thr | calib / test IoU (plain) |
|---|---|---|---|---|
| 0 | 0.55 | 0.7021 / 0.7138 | 0.55 | 0.6987 / 0.7079 |
| 1 | 0.60 | 0.7012 / 0.7039 | 0.55 | 0.6966 / 0.7102 |
| 2 | 0.60 | 0.7028 / 0.7066 | 0.60 | 0.6986 / 0.7014 |

These equal `students_tta_best.json` and `students_best.json` to four decimals.

## Step 2 to 4: city pass, area bias, panels
| Seed | raw roof km2 (TTA8, thr above) | plain raw roof km2 | area bias calib / test | panels on roof km2 (scale 2.6 / 3.4) |
|---|---|---|---|---|
| 0 | 51.02 | 51.03 | 1.137 / 1.030 | 0.4675 / 0.2936 |
| 1 | 48.50 | 51.64 | 1.088 / 0.978 | 0.4661 / 0.2928 |
| 2 | 49.09 | 49.21 | 1.096 / 0.989 | 0.4666 / 0.2931 |
| mean | 49.54 | | | |

Self-trained CrossEarth for comparison: 52.91 km2 raw, bias 1.17 / 1.07; shifted-OB ResNet: 53.31 km2.
The panels are the saved masks of the solar model (`data/jaipur_panel_s2.6`, `s3.4`, not re-run) intersected with the
student's roofs in memory; existing PV is 93.2 to 93.5 MWp (scale 2.6) and 58.6 to 58.7 MWp (scale 3.4), a lower bound.

## Step 5: energy (GWp = roof / bias x k_usable / m2_per_kWp - panels x 0.20; TWh/yr = GWp x 1630 x 0.95 / 1000)
Range = calib-half bias .. test-half bias of the same model. Central case: k_usable 0.50, 10 m2/kWp.

| Case | Seed 0 | Seed 1 | Seed 2 | Mean of seeds | Self-trained CrossEarth |
|---|---|---|---|---|---|
| **k 0.50, 10 m2/kWp** GWp | 2.15 to 2.38 | 2.13 to 2.39 | 2.15 to 2.39 | **2.14 to 2.39** | 2.17 to 2.38 |
| TWh/yr | 3.33 to 3.69 | 3.31 to 3.69 | 3.32 to 3.70 | **3.32 to 3.69** | 3.36 to 3.68 |
| k 0.60, 10: GWp / TWh | 2.60-2.88 / 4.02-4.46 | 2.58-2.88 / 4.00-4.46 | 2.60-2.89 / 4.02-4.47 | 2.59-2.88 / 4.01-4.46 | 2.62-2.87 / 4.06-4.45 |
| k 0.33, 10: GWp / TWh | 1.39-1.54 / 2.15-2.39 | 1.38-1.54 / 2.13-2.39 | 1.39-1.54 / 2.15-2.39 | 1.38-1.54 / 2.14-2.39 | 1.40-1.54 / 2.17-2.38 |
| k 0.30, 10: GWp / TWh | 1.25-1.39 / 1.94-2.16 | 1.24-1.39 / 1.93-2.16 | 1.25-1.40 / 1.94-2.16 | 1.25-1.39 / 1.93-2.16 | 1.26-1.39 / 1.96-2.15 |
| k 0.50, 12: GWp / TWh | 1.78-1.97 / 2.75-3.05 | 1.76-1.97 / 2.73-3.05 | 1.77-1.98 / 2.75-3.06 | 1.77-1.97 / 2.74-3.05 | 1.79-1.97 / 2.77-3.05 |
| k 0.30, 12: GWp / TWh | 1.03-1.14 / 1.59-1.77 | 1.02-1.15 / 1.58-1.78 | 1.03-1.15 / 1.59-1.78 | 1.03-1.15 / 1.59-1.77 | 1.04-1.14 / 1.61-1.77 |

Full grid (k 0.60 / 0.50 / 0.33 / 0.30 x 10 / 12 m2/kWp) is in `results.json`.

## Step 6: worked example for the pixels-to-energy slide (central case)
1,000 roof px x 0.266^2 = 70.76 m2 -> x 0.50 = 35.38 m2 usable -> / 10 m2 per kWp = 3.54 kWp -> x 1,630 x 0.95 = 1,548.5 kWh/kWp/yr
-> 5,478 kWh = **5.5 MWh/yr**.

## Reading
- The student gives the same energy as self-trained CrossEarth within 1.5%: 2.14 to 2.39 vs 2.17 to 2.38 GWp. The raw roof area is
  about 6% smaller (49.5 vs 52.9 km2), but dividing by the model's own hand-measured area bias cancels it.
- Seed spread of the central case is under 1% (2.13 to 2.15 low end, 2.38 to 2.39 high end).
- Seed 1 has a different TTA threshold (0.60) and a plain/TTA raw area gap of 3 km2 (51.6 vs 48.5): its area is threshold-sensitive,
  but the bias correction absorbs it.
- Not recomputed: the solar model's panel masks (reused, as saved); k_usable and m2/kWp are assumptions, not measurements;
  the bias comes from the 166 best crops only (calib 85 / test 81), single threshold per seed.

## Step 7: existing rooftop PV, on the student's roofs (added by the parallel session, same day)
Panel masks from the solar model (BDAPPV + negatives, `2026-11-20-solar-with-negatives`, val IoU 0.823 on French data) intersected
with each seed's student roof mask, then averaged over the 3 seeds (seed spread about 0.3%). Capacity on a module-area basis:
0.20 kW per m2 of panel (eta 0.20). Energy at the same 1,630 x 0.95 = 1,548.5 kWh/kWp/yr as the potential. Computed in
`compute_energy.py` (`existing_pv` block of `results.json`, with an assert that 1 km2 of modules = 200 MWp).

| Solar-model input scale | Panels on roofs | Share of raw roof (49.5 km2) | Capacity | Energy |
|---|---|---|---|---|
| **2.6 (main)** | **0.467 km2** | 0.94% | **93.3 MWp** | **144.5 GWh/yr (0.145 TWh)** |
| 3.4 (cross-check) | 0.293 km2 | 0.59% | 58.6 MWp | 90.8 GWh/yr (0.091 TWh) |

Off-roof panel area (scale 2.6): 0.008 km2, not counted.

**Both parts together (central case, k 0.50, 10 m2/kWp, mean of 3 seeds):**

| | GWp | TWh/yr |
|---|---|---|
| Remaining roof potential (existing PV already subtracted) | 2.14 to 2.39 | 3.32 to 3.69 |
| Existing rooftop PV (lower bound) | 0.059 to 0.093 | 0.09 to 0.14 |
| Gross (remaining + existing at scale 2.6) | 2.24 to 2.48 | 3.46 to 3.84 |

Existing PV is 3.8 to 4.2% of the gross capacity. Same numbers as on CrossEarth roofs (0.468 km2 / 93.5 MWp): the panels sit on
roofs that both models find.

Caveats, to say out loud:
- **No Jaipur panel labels, so no Jaipur panel IoU.** Only false-positive checks and a visual gallery check. The model misses parts
  of some arrays, so this is a **lower bound**.
- The panel area is raw (no area-bias correction, unlike the roof area). The bias is unknown, since there are no panel labels.
- The two bases differ on purpose. Existing PV counts modules (0.20 kW per m2 of panel). Potential counts roof
  (k_usable x 0.1 kW per m2 of roof), which already allows for row spacing and access.
- Not checked against installed-capacity data for these 168 km2: no Jaipur-level figure was found.
