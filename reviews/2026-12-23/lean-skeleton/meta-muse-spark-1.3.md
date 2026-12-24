Your plan misdiagnoses the swaps. Blunt version:

1. **Keep eyes/ears.** Removing them will make back-views *worse, not better*. Face asymmetry is the strongest facing cue. Your swaps - 22/44 vs stock 0/44, 1/44 with clean labels - come from labels, not joints: eyes/ears marked `visible` when hidden + ~6/35 systematically swapped pseudo-labels. Fix labels: face hidden = eyes/ears invisible/occluded with loss masked, never visible at a guessed location.

2. **Keep nose, drop neck.** Nose is free, well-pretrained orientation signal. Your neck - nose-copy, ill-defined - adds only noise. You don't need it for kick reconstruction.

3. **Ankle-copy is sound, eye-copy was fatal.** That's why toes never left the eyes. Still better cheap: copy ankle rows *plus fixed downward bias* - e.g. init coordinate bias to ankle + ~0.05 body-height along shin direction. Don't mean with knee, that pulls up the leg.

4. **"Fewer joints = easier" is mostly myth here.** DETR predicts all joints from one person query - shared features, capacity is not your limit with 15 vs 20 heads. What limits toes: a) ~300 noisy pseudo-labels with swapped sides, b) no augmentation, c) loss that punishes unlabelled joints instead of ignoring them, d) teacher ceiling - whole-body ViTPose itself is 2.4-3.9% on your hands. Proof: fine-tuning already hurt body: ankles 4.0 stock -> 4.5 / 8.5.

5. Three 25-min runs:
A) 19 joints = COCO17+2 toes, 6 fixes + visibility corrected + unlabeled masked, toes=ankle+offset.
B) Same as A but freeze backbone + 17 body rows, train only 2 toe rows.
C) Same as A but with flip/augmentation on. Pick winner on hand-marked ankles+swaps, not pseudo-val.

6. **Yes - stop fine-tuning body.** Best 2-day path: keep stock 17 frozen for body, distill toes only from whole-body ViTPose on thousands of unlabeled broadcast frames with proper masking/augmentation. You get stock body for free and toe supervision at scale. Full fine-tune on 281 bad labels can only degrade.


cost: $0.0078
tokens: 974 in, 1551 out