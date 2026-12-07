# Evaluation

## Detection

The collection has eight development photos and 22 test photos. One ambiguous development photo was unscored. Related scenes were kept in the same split. The test set contains 11 easy, 10 medium, and four hard targets.

The detector considers proposals with person scores at least 0.10. During fusion, proposals are grouped greedily around a seed at IoU ≥ 0.55. Each view contributes at most one proposal per group. Coordinates are averaged by score, and the mean score receives a 10% boost per additional contributing view. The final score cutoff is 0.30. The shape filter rejects width/height ratios above 0.934, which is 1.2 times the maximum measured development reference ratio.

We match retained boxes in descending score order. A target can contribute one hit at box IoU ≥ 0.50. Duplicates, bystanders, and unmatched boxes contribute false positives. F1 uses pooled counts across the 22 photos. Precision rose from 57.9% to 66.7%, and recall rose from 44% to 56%. The final configuration retained all 11 original hits.

Photo 16 illustrates a removed false box. The performer remains undetected.

## Segmentation

All comparisons use the tight box of a manual target trace. Mask IoU divides the pixel intersection of the predicted silhouette and trace by their union at source resolution. Raw GrabCut uses five iterations with seed 488 and a working long edge capped at 1,200 pixels. Each pose fit uses a trace from another photo.

| Photo | Raw GrabCut | Best preprocessing | Selected pose transfer | Photoshop box prompt | Photoshop unprompted, clipped |
| --- | ---: | ---: | --- | ---: | ---: |
| 7 | .580 | .703 | .901 · centered stretch from 17 | .699 | .703 |
| 8 | .393 | .523 | .930 · connected part fit from 7 | .372 | .217 |
| 17 | .782 | .800 | .915 · two-way boundary GrabCut in a 2 px band from 7 | .961 | .873 |
| 24 | .288 | .413 | .707 · uniform transfer plus bounded part fit from 7 | .545 | .983 |
| Mean | .511 | .610 | .863 | .644 | .694 |

The highest-scoring tested pose variant was selected separately for each photo. The Photoshop box-prompt coordinates were unrecorded. The other Photoshop condition used full-image selection followed by clipping to the trace box. Each mean weights the four photos equally.

![Mask overlays for Photos 8 and 24 comparing the manual trace, pose transfer, Photoshop with a box prompt, and unprompted Photoshop followed by clipping. Teal shows overlap, gold shows missed foreground, and purple shows extra foreground.](mask-overlap-comparison.png)

Pose transfer recovers Photo 8’s upright outline at 0.930 IoU. On Photo 24 it misses the raised arms, while unprompted Photoshop followed by clipping reaches 0.983 IoU.

The box-sensitivity experiment evaluated six methods on 36 boxes, giving 216 scores. Expanding both box dimensions up to 25% lowered mean GrabCut IoU from .511 to .414. Photo 7 improved from .580 to .692 at its best tested expansion. The study measured segmentation given known localization. Performance when feeding boxes from the detector into segmentation remains unmeasured.
