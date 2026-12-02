# Slide update handoff (2026-11-25): new energy + IoU numbers for the Canva deck

Open this in a desktop chat that has the Canva connector, give it the deck link, and apply the table below.
All numbers are measured in this repo; sources are listed per row. Nothing here is committed yet.

## What changes on the slides

| Slide detail | Old | New | Source |
|---|---|---|---|
| Energy headline | 5.3-6.0 GWp, 8.2-9.3 TWh/yr | **2.6-2.9 GWp, 4.0-4.5 TWh/yr** (technical potential, study area 168 km²) | `experiments/2026-11-25-hand-review-subsets/recompute_energy_ce.py` |
| Honest range | not shown | **1.0-2.9 GWp, 1.5-4.5 TWh/yr** (k_usable 0.30-0.60, 10-12 m²/kWp) | same |
| Capacity density | 5 m²/kWp (modules on 100% of usable roof) | **10 m²/kWp** (MNRE FAQ / Phase II guideline; PIB 10-12) | `experiments/2026-11-24-energy-density-fix/README.md` |
| Existing rooftop PV | 56-89 MWp | **59-94 MWp**, lower bound (scale 3.4 / 2.6); 0.29-0.47 km² of panels on roofs | `existing_pv_ce_s{2.6,3.4}.json` |
| Roof model behind the energy figure | ResNet34 on shifted Open Buildings labels | **Self-trained CrossEarth + TTA**, label-free; 52.9 km² raw roof (ResNet gave 53.3) | city pass, `data/jaipur_ce_selftrain_maps` on DGX |
| Area bias (pred / hand roof area) | 1.21 calib / 1.07 test | 1.17 calib / 1.07 test (166 best crops); 1.25 / 1.09 on all 187 | `subsets_187_output.txt` |
| Best hand IoU | 0.717 (152 crops) | 0.715 on all 187 crops; **0.726 on the 166 best-quality crops**; 0.720 on keep+maybe (180) | `subsets_187_output.txt` |
| CrossEarth vs Open-Buildings ResNet (+TTA) | not shown | 0.726 vs 0.714 (best set): gap ~0.01, inside the ±0.025 CI, same on every subset | same |
| Panel detector accuracy | 0.848 shown as if general | **No Jaipur panel IoU exists** (no Jaipur panel labels). 0.848 / 0.823 are French BDAPPV data | `experiments/2026-11-20-solar-with-negatives/README.md` |

Keep the all-crops row next to the cleaned rows: picking crops by label quality can flatter the models.

## Outside sanity checks (for cross-questions)
- Density: ours ~15-17 MW/km² (central case) vs Greenpeace 2018 Hyderabad 2.7 / Chennai 3.15 MW/km², CSTEP Raipur
  1,420 MW (2.8-6.3 MW/km² depending on city area). Ours is a dense core, so higher is plausible but not proven.
- Existing PV: Rajasthan ~771 MW under PM Surya Ghar (May 2026 report), ~2.4 GW across all rooftop schemes; no Jaipur figure found.
- Published PV segmentation IoUs (HyperionSolarNet 0.82, Morocco DeepLabV3+ 0.89) are in-domain; none cross-country.
- Kasmi et al. 2025 (Environmental Data Science): rooftop-PV models are unreliable under distribution shift.
- Rural-India roof study (ISPRS 2025): mIoU 0.36 -> 0.61 after super-resolution (loose comparison only).

## Likely questions and safe answers
- "Panel IoU on Jaipur?" None; false-positive checks + visual check; existing PV is a lower bound.
- "How was energy validated?" No installed-capacity ground truth; cross-checked vs Greenpeace, CSTEP, MNRE density;
  k_usable dominates the error.
- "Did you train on your test labels?" No. Hand labels only measure; hand fine-tuning was tried and gave no reliable gain.
- "Is CrossEarth really better?" Not resolved: ~0.01 lead, inside the CI, one seed. It is label-free, that is the claim.

## Still open
- Canva connector was not available in the Claude Code session; edit the deck from a chat that has it.
- Local files still quoting old numbers: `docs/report/ppt_slides_v2.md`, `ppt_round2_spec.md`, `ppt_visual_plan.md`,
  `sota_standouts.md` (section 11 still says 4.59 GWp).
- Check how D14 defined k_usable: if it already includes row spacing, 10 m²/kWp double-counts it.
- Uncommitted: `scripts/d16_capacity_estimate.py` (now `--m2_per_kwp`), `scripts/panel_masks_jaipur.py`,
  `scripts/rescore_hand_subsets.py`, `scripts/rescore_hand_187.py`, `scripts/r34_probs_for_dir.py`,
  `experiments/2026-11-24-energy-density-fix/`, `experiments/2026-11-25-hand-review-subsets/`, this file.
