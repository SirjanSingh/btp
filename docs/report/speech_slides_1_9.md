# Round 2 talk, slides 1 to 9

In the live Canva deck Datasets is slide 9 and Method overview is slide 10, so this covers 1 to 9.
If your part stops at slide 8, give slide 9 to the next person.
Time: about 6 minutes. That assumes a 12 to 15 minute talk, so check your slot.

## How to prepare

1. Read the speech aloud twice, then do it twice more looking only at the slides. Use a timer.
2. Learn the first line and the handover line by heart. Understand the rest, don't memorise it.
3. Know these numbers cold: 7.5 vs 26.6 cm, 23×, 78%, 0.154, 0.706, 166 = 85 + 81.
4. Point at the thing you are talking about (table row, orange bar, picture).
5. If you don't know an answer, say "we haven't measured that". Don't guess.

## Things to keep in mind

1. **Slide 8 does not show the final student.** The picture comes from the self-trained CrossEarth model. The chart and the 93% come from a ResNet-34 trained on shifted building footprints, on the older 76 test crops. Never say "our student" there.
2. **Don't say "we used no labels".** Say "no Jaipur labels were used for training". Hand labels are used to pick the threshold, to test, and to correct roof area for the energy number.
3. **Don't say the models never saw the test images.** 30 of the 166 crops were not removed from the unlabelled image pool.
4. **Slide 7 is not a ranking.** Don't say we beat the rural India 0.61. That one is mIoU, a different measure.
5. **Say "we did not find"** for the open tool (slide 3) and the Indian benchmark (slide 7).

## Speech

### Slide 1, title (20 s)

> Good morning. I am Sirjan, and with me are Priyal and Khushi. Our project is energy generation estimation from satellite images. In the first round we trained our models on foreign data. In this part we moved to Jaipur, and we adapted to it without using any Jaipur labels for training.

### Slide 2, outline (15 s)

> First I will cover the motivation and a short recap, then the problem, objectives, related work and datasets. After that the method, results, the energy estimate for Jaipur and future work will be covered.

### Slide 3, motivation (40 s)

> So India is pushing rooftop solar through PM Surya Ghar, which started in 2024 and targets one crore households. But planners still don't have a city wide map of how much solar the roofs can hold, and surveying roof by roof does not scale. Satellite images already cover our cities, so a model can do this measuring. On the right you can see a dense Jaipur neighbourhood, and next to it the roof area our model marks. The problem is that models trained on Western cities don't work well on Indian roofs, because these roofs are small, flat, packed together and have things like water tanks on them.

### Slide 4, Round 1 recap (35 s)

> This is a quick recap of Round 1. We find the roofs and solar panels using segmentation, then convert pixels into square metres, and then calculate energy. We score the models using IoU, which is the overlap between the predicted area and the true area, and 1 is perfect. The roof model got 0.8664 on the full AIRS test set and the panel model got 0.848 on BDAPPV. But AIRS is from New Zealand and BDAPPV is from France, so both scores are on foreign data.

### Slide 5, problem statement (60 s)

> So our problem is to estimate rooftop solar for an Indian city when nobody has labelled that city. This table shows why it is hard. AIRS images are 7.5 cm per pixel but Jaipur images are 26.6 cm, so we see much less detail. The median building is 913 pixels in Jaipur against 21,084 in AIRS, which is about 23 times smaller. Roofs cover about 28 percent of the area in Jaipur compared to about 8 percent in AIRS, and 78 percent of buildings touch a neighbour. Also AIRS images are corrected to look straight down, but Jaipur tiles are taken at an angle. So when we ran the AIRS model on our hand labelled Jaipur roofs, the IoU was only 0.154.

### Slide 6, objectives (40 s)

> We had five objectives. First, segment Jaipur roofs without using Jaipur labels for training. Second, test it properly, so we hand labelled Jaipur crops, reviewed them and kept 166. Third, compare different kinds of methods, which are the source only model, image translation, domain adaptation, weak labels and foundation models. Fourth, distil into a small ResNet-34 student which can run on the whole city. And fifth, turn roof pixels into kWp and kWh per year, and also show how uncertain that number is.

### Slide 7, state of the art (55 s)

> This is where building segmentation stands today. Supervised models, which have thousands of labels, reach about 0.83 on Inria and about 0.92 on WHU. Without target labels, a zero shot pipeline called Grounded-SAM reaches about 0.71 on WHU, and CrossEarth is a remote sensing foundation model which we also use. Then there is work on misaligned labels like OMAF and Align and Segment, and domain adaptation methods like DAFormer, HRDA, MIC and DUDA. Our student is the orange bar at 0.706. These are different datasets and test setups, so the chart is only for scale and it is not a ranking. The gap we saw is that we did not find a public hand labelled roof benchmark for urban India.

### Slide 8, why we sit below supervised (55 s)

> So why are we around 0.71 and not 0.9? We checked where the wrong pixels are, using an earlier ResNet-34 model of ours which also scored 0.706. About 93 percent of them are on roof edges or partly covered roofs, and very few are from buildings which were fully missed or made up. If we ignore a 3 pixel band around each edge, which is about 80 cm, the IoU goes up to 0.776. The picture is one example crop from another of our models, picked because the edge errors are easy to see. As for the reasons, the roofs are tiny and crowded, the images are at an angle so building footprints sit 1.6 to 2 metres off the roofs, and even our annotators drew roofs differently.

### Slide 9, datasets (45 s)

> Coming to the datasets. Our source is AIRS from Christchurch, with 7.5 cm aerial images, full roof masks, and 857 training and 94 validation images. Our target is Jaipur, with 16 large tiles covering about 175 square km at 26.6 cm per pixel, and no training labels. For evaluation we use the 166 reviewed hand labelled crops, split by tile into 85 for calibration and 81 for test. The calibration half is where we pick the threshold. The teacher model uses 8,920 unlabelled crops cut from these tiles. Now my teammate will explain the method.

## Likely questions

| Question | Answer |
|---|---|
| Resolution is 3.55× coarser, so why are buildings 23× smaller? | 3.55× per side is about 12.6× fewer pixels per building. Jaipur buildings are also smaller on the ground (64.7 vs 118.6 m² median). 12.6 × 1.8 is about 23. |
| How do you know 28% and 78% without labels? | From Google Open Buildings footprints, not our hand labels. 78% is footprints (confidence 0.75 or more) within 0.5 m of another one. |
| Are 0.154 and 0.706 on the same test? | No. 0.154 is on the earlier 152 crops at a fixed 0.5 threshold. 0.706 is on 81 test crops with the threshold from calibration. On the 166 the AIRS model gets 0.155, so the story is the same. |
| Did you keep only the easy crops? | The review was on label quality. Dropping the other 21 lifts every model by about 0.01 and the ranking stays the same. |
| Were test images used in training? | No hand label is used in training. The original 152 crops were also kept out of the unlabelled pool, the 30 added later were not. Without those 30 the student scores 0.714 to 0.718, so it does not inflate the result. |
| CrossEarth was trained with labels, right? | Yes, on WHU, which is not Jaipur. Our claim is only about Jaipur labels. |
| Why is the slide 8 analysis not on the student? | It was run on the ResNet-34 trained on building footprints and not repeated on the student. On the reviewed 166 set that model goes from 0.704 to 0.773 with the band ignored, so the pattern is the same. |
| Why not label Jaipur and train on it? | Labelling every new city is slow. Fine tuning the earlier ResNet-34 on 76 hand crops also did not reliably help. |
| What do annotator area ratios 1.02 and 1.24 to 1.37 mean? | Hand drawn roof area divided by Open Buildings area for each annotator. One was almost equal, the others drew 24 to 37% more. |
| What is Align and Segment's 0.54 to 0.62? | 0.54 is the overlap of the raw shifted labels with correct ones, 0.62 is their method. ReBO data, 41 cities, 50 cm. |
| kWp vs kWh/yr? | kWp is the power panels give in standard sunlight. kWh/yr is the energy they produce in a year. |

**Agree with your team before the talk:** what you will say if asked where the Jaipur imagery comes from. The repo notes it looks Google sourced and the licence question is not resolved.

**Tell whoever takes slide 10:** "best 0.724" is the 3 seed average on the 136 crop subset with test time augmentation, but the footnote says the other scores are on 81 test crops of the 166.
