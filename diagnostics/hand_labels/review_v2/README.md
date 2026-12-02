# Hand-label review v2 (24 Nov 2026)

Sirjan reviewed all 187 hand-labelled crops in the review page (`labelling/r12_batch2/review/hand_label_review.html`,
local only: it embeds the Google imagery, whose licence is unresolved). Priyal's verdicts have not been merged yet.

| Verdict | Crops | Meaning |
|---|---|---|
| best | 166 | keep for evaluation |
| usable | 14 | fine but not among the best |
| bad | 7 | remove |

The 187 are the 152 crops of the earlier eval set plus Khushi's 35 round-2 crops (`G:\amzn\khushi_extra35_labels.zip`,
LabelMe 7.9.1, masks from `masks_with_gaps.py`, 8 of them all-black because no polygons were saved).
Annotators: Khushi 130 (50 own + 45 of Priyal's folder + 35 extra), Priyal 50, Sirjan 7.

## Files

| File | What it is |
|---|---|
| `handreview_sirjan_2026-11-24.json` | the raw export from the review page (`handreview/1` format). Merge Priyal's file with it in the page's "Final keep list" tab |
| `index_v2_all.csv` | all 187 crops with a `review` column (best / usable / bad) |
| `index_v2_best.csv` | the 166 `best` crops, the new evaluation set |
| `index_v2_best_usable.csv` | best + usable (180) |
| `masks/` | the 187 hand masks (255 = roof). Mirror of `data/hand_r12b2/masks/` on the DGX |

Columns are those `scripts/score_models_hand.py` expects (`name,img,mask,ob,bin,annotator,split,half`) plus
`review`, `origin`, `blank_mask`, `ob_roof_pct`. Paths are relative to the repo root **on the DGX**.
`half` follows the existing rule (test = tiles 1-1, 2-2, 4-3, 1-3, 2-4, 3-1, 3-3, 4-1; calib = the rest).

## On the DGX (`~/btp/data/hand_r12b2/`)

- `masks/` now holds all 187 masks (35 new).
- `extra35/images/` and `extra35/ob/` hold the round-2 images and Open Buildings references.
- `review_v2/` holds the three index CSVs and the verdict JSON. Every path in `index_v2_all.csv` and
  `index_v2_best.csv` was checked to exist.

Score the new set:

```bash
./run_docker.sh 4 "python scripts/score_models_hand.py --index data/hand_r12b2/review_v2/index_v2_best.csv \
    --models data/hand_r12b2/models.csv --out diagnostics/hand_labels/models_v2_best.json"
```

The flags match the script's argument list (`--index`, `--models`, `--out`). The run that produced the scores below is `score_v2.sh`.

## Caveats

- Numbers on the 166-crop set are not comparable with the 152-crop numbers in the earlier README. Re-score the models you
  quote on the same set.
- `map67_2-1_012800_008192` is marked best with an empty mask while Open Buildings has 0.1% roof there (a speck).
- The images are not in this folder and must not be pushed to the public repo.

## Scores on the reviewed sets (24 Nov 2026, DGX GPU 5, threshold 0.5, `Device: cuda:0`)

Only 9 rooftop checkpoints still exist on the DGX (the rest were deleted for quota), so this is a subset of the earlier
29-model table. Full tables: `models_v2_best.md`, `models_v2_all.md`, `models_old152.md` (plus `.json` with per-bin,
per-annotator and bootstrap numbers). Run script: `score_v2.sh`.

| Model | old 152 | all 187 | **best 166** |
|---|---|---|---|
| ResNet34, OB all-conf, shifted (best model) | 0.675 | 0.666 | **0.689** (95% CI 0.669-0.710) |
| ResNet34 shifted, seed 43 / 44 | 0.671 / 0.668 | 0.663 / - | 0.685 / 0.683 |
| MiT-B2 all-conf, shifted | 0.668 | | 0.681 |
| ResNet34 conf>=0.75, shifted | 0.658 | | 0.670 |
| ResNet34 OB all-conf, unshifted | 0.632 | | 0.643 |
| Open Buildings itself | 0.504 | | 0.514 |
| Annotation-free arm R / DUDA | 0.317 / 0.274 | | 0.328 / 0.278 |
| AIRS seed | 0.154 | | 0.155 |

- The old-152 column reproduces the earlier README (0.632 for the unshifted ResNet34), so the pipeline is unchanged.
- Dropping the 21 non-best crops lifts every model by about 0.01 and leaves the ranking identical.
- Adding Khushi's 35 round-2 crops (all 187) lowers scores by about 0.01 (0.666 for the best model).
- Hand IoU depends on who drew the crop: for the best model on the 166 set, Priyal's 48 crops score 0.77, Sirjan's 5 score
  0.69 and Khushi's 113 score 0.65. Part of that may be Khushi's 2 px gaps between touching roofs, so a gap to the
  other labelers is not necessarily label noise.
- Not scored here: the Nov 22 student and CrossEarth models (0.712 / 0.717), whose checkpoints are not in the models lists.

## Teacher-student models (Priyal's pipeline) on the reviewed sets (25 Nov 2026)

Teacher = CrossEarth WHU-Building-A2S (no Jaipur training). Student = ResNet34 U-Net trained on the teacher's soft maps of
unlabelled Jaipur tiles. Self-trained CrossEarth (`merged_r1`) = CrossEarth adapters fine-tuned on pseudo-labels. None use
Open Buildings or hand labels. Protocol is the one in `experiments/2026-11-22-crossearth-hand-scoring/README.md`: threshold
chosen on the calib half, IoU on the test half (81 crops for "best 166", 68 for the 136 crops that were in the original 152).
Files: `students_*.json/.md` (plain, thr 0.5, pooled), `students_tta_*.json` (calib/test + 8-way TTA), `ce_*.json` (CrossEarth),
run with `run_nocache.py` (stops the scripts writing large `_probs.npz` caches; the DGX quota was almost full).

Test IoU, threshold from calib (TTA = 8-way dihedral):

| Model | best 166 plain | best 166 TTA | 136 clean plain | 136 clean TTA |
|---|---|---|---|---|
| Old best: ResNet34, shifted OB labels | 0.704 | 0.714 | 0.711 | 0.719 |
| Student, seed 0 / 1 / 2 (6 epochs) | 0.708 / 0.710 / 0.701 | 0.714 / 0.704 / 0.706 | 0.714 / 0.717 / 0.718 | 0.721 / 0.724 / 0.726 |
| CrossEarth teacher, zero-shot | 0.655 | 0.689 | 0.670 | 0.712 |
| **Self-trained CrossEarth (r1)** | **0.719** | **0.726** | **0.727** | **0.733** |

Plain pooled IoU at a fixed 0.5 threshold on all 166 best crops (`students_best.md`): old best 0.689, students 0.698 to 0.707,
self-trained CrossEarth 0.713.

Reading:
- The ResNet34 students are NOT clearly better than the old best. At a fixed 0.5 they look +0.015 ahead, but the old model's
  best threshold is about 0.40, and with thresholds tuned the same way the gap is -0.002 to +0.006 (paired 95% CI includes 0).
  Do not quote the fixed-0.5 gap.
- Self-trained CrossEarth is the best model on both sets, about +0.015 over the old best. Its test CI (0.693 to 0.743 plain)
  overlaps the old model's, there is one run and no paired bootstrap, so treat it as a likely but unproven gain.
- The teacher step helps the teacher a lot (0.689 to 0.726 with TTA) but a plain label-free student only matches the OB-trained model.
- Leakage caveat: the students' and teacher maps' training pool skipped the original 152 crops by name, not Khushi's 35 round-2
  crops. The "136 clean" columns avoid that; they are the ones to quote. Self-trained CrossEarth's pseudo-label cut-offs were also
  chosen on the original calib half.
- Not scored: the 15-epoch/ensemble students with TTA, the 50-epoch students from `experiments/2026-11-24-student-50ep`, and
  CrossEarth round 2 (`work_selftrain/r2`, unmerged: merging writes 1.6 GB and the quota has about 150 MB free).
