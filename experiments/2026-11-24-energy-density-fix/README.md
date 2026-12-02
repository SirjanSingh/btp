# 2026-11-24-energy-density-fix: capacity per m² of roof was about 2x too dense

| | |
|---|---|
| **Status** | done: recomputed from saved numbers, no new training or GPU run |
| **Date** | 2026-11-24 |
| **Code** | `recompute.py` (this folder); `scripts/d16_capacity_estimate.py` (now takes `--m2_per_kwp`) |
| **Results** | `energy_recomputed.json` |

## Why
Before the presentation we checked the energy figure against outside sources. The earlier
chain was `capacity = usable roof area x 0.20 kWp/m²`. That is 200 Wp per m², or 5 m² per
kWp, which means solar modules cover every square metre of the usable roof.

Real rooftop systems do not do that. They need row spacing so panels do not shade each other,
plus walkways and access. India's MNRE consumer FAQ and Phase II guideline say about **10 m²
of shadow-free roof per kWp**, and a PIB note says 10-12 m². So the old chain was about 2x
too high, assuming our `k_usable` means shadow-free usable area.

Cross-check against outside per-area figures (areas are not like for like, so this is rough):

| Source | MW per km² |
|---|---|
| Old chain, 5.2-5.9 GWp over about 175 km² | 30-34 |
| Greenpeace 2018, Hyderabad / Chennai | 2.7 / 3.15 |
| CSTEP, Raipur 1,420 MW (city area disputed, 226 or 504 km²) | 2.8-6.3 |

## What changed
- `scripts/d16_capacity_estimate.py`: `kwp = usable_m2 / m2_per_kwp`, default 10.0, new flag
  `--m2_per_kwp`. `--eta` now only converts existing-panel area to kWp.
- Existing panels (0.444 km² on roofs, 89 MWp) are subtracted as capacity, not as area.
- Everything else is unchanged: raw roof 53.3 km² at threshold 0.4, hand-measured area bias
  1.21 calib / 1.07 test, PVOUT 1,630 x derate 0.95.

## Result
The old 5.0 m²/kWp rows reproduce the earlier README exactly (5.20 / 5.89 GWp, 8.0 / 9.1
TWh), so the recompute matches the earlier run. With a realistic density (10-12 m²/kWp):

| k_usable | 10 m²/kWp | 12 m²/kWp |
|---|---|---|
| 0.60 (current assumption) | 2.56-2.90 GWp, 4.0-4.5 TWh | 2.11-2.40 GWp, 3.3-3.7 TWh |
| 0.50 | 2.11-2.40 GWp, 3.3-3.7 TWh | 1.75-1.99 GWp, 2.7-3.1 TWh |
| 0.33 (Mumbai-like) | 1.36-1.55 GWp, 2.1-2.4 TWh | 1.12-1.28 GWp, 1.7-2.0 TWh |
| 0.30 (Bhopal, only verified Indian source) | 1.23-1.41 GWp, 1.9-2.2 TWh | 1.01-1.16 GWp, 1.6-1.8 TWh |

Each cell runs from the calib to the test area bias.

**Full range 1.0-2.9 GWp, 1.6-4.5 TWh/yr. Central case (k 0.60, 10 m²/kWp): 2.6-2.9 GWp,
4.0-4.5 TWh/yr.** That is about 15-17 MW/km², still above Greenpeace and Raipur, which is
plausible for a dense core but not proven.

## Caveats
- `k_usable` and `m2_per_kwp` can overlap. If `k_usable` was meant to include spacing, 10 m²/kWp
  double-counts it. The literature range for `k_usable` (0.30-0.60) is for shadow-free area,
  which is why we pair it with 10-12 m²/kWp. This should be confirmed against D14's definition.
- Technical potential only. Not a forecast, no economics or adoption.
- The MNRE and PIB figures are from the MNRE consumer FAQ and a 2022 PIB note, read via search
  snippets, not the original PDFs.
- The slides and `docs/report/*` still quote 5.3-6.0 GWp and 8.2-9.3 TWh; they need updating.
