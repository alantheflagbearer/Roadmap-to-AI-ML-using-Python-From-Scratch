# Week 29: Advanced Computer Vision (Days 196–202)

Week 29 goes past the plain convolutional network: training on mixed pictures (mixup and CutMix), the Vision Transformer built from scratch (patch embeddings, attention over patches), an honest comparison of CNNs and ViTs, self-supervised pretraining without labels (SimCLR), fine-tuning a network pretrained on ImageNet, and Grad-CAM, which shows where a network looked. Most days are NumPy on MNIST digits (Day 198 also uses Day 47's junction pictures); Day 201 uses PyTorch with a pretrained ResNet-18 and a slice of CIFAR-10, downloaded outside the repo. Days 196–201 each get the full-depth lesson plus a short `dayNN_exercise.py` holding that day's part, and Day 202 adds Grad-CAM and uses the week's parts in one build, on MNIST's test digits read once. See [`full_syllabus_days_1_365.md`](../full_syllabus_days_1_365.md) for the week's plan.

## Day 196 — Mixup and CutMix: training on pictures that never existed
[`day196_mixup_cutmix.py`](day196_mixup_cutmix.py) builds mixup (two pictures and their one-hot answers blended by one weight drawn from Beta(alpha, alpha)) and CutMix (a box of one picture pasted onto another, the answer split by the area each shows), and trains Day 189's small CNN with 10 outputs on 1,000 MNIST digits for 100 passes. Settings are chosen on validation digits 0–4,999 and reported on 5,000–9,999; the test digits are not used.

- **Choosing alpha:** at alpha 0.1 only 0.189 of batches really mix (weight between 0.1 and 0.9); at alpha 1, 0.801. On the choosing half, mixup 0.1 and CutMix 0.3 were best, by margins of about one seed's spread.
- **Without augmentation the network grows more sure as it memorises:** accuracy stayed near 0.905 while NLL rose from 0.374 to 0.560 over the passes.
- **Three seeds:** none 0.9264, a 2-pixel shift 0.9586, mixup 0.9243, CutMix 0.9224, shift + mixup 0.9677, shift + CutMix 0.9708. Alone, mixing did not raise accuracy; mixup cut NLL from 0.422 to 0.275, CutMix left the network under-confident (mean confidence 0.797 for accuracy 0.9224).
- **Calibration and occlusion:** CutMix's bins were right more often than it claimed (0.55 sure, 0.77 right). With a 12 x 12 square erased it lost 0.1355, against 0.2489 without augmentation and 0.3655 with the shift.
- **Ten times more data:** 10,000 digits without augmentation gave 0.9757, better than every method on 1,000; there, mixup still lowered NLL (0.084 against 0.117) and CutMix was the only method below no augmentation (0.9733).

Study guide: [`day196_mixup_cutmix_complete_guide.pdf`](day196_mixup_cutmix_complete_guide.pdf) · Syntax walkthrough: [`day196_syntax_line_by_line.pdf`](day196_syntax_line_by_line.pdf) · [Run output](day196_run_output.txt)

Exercise: [`day196_exercise.py`](day196_exercise.py) holds `onehot`, `soft_ce`, `mixup`, `rand_box`, `cutmix`, `shift`, `digit_cnn`, `train_aug`, `ece` and `evaluate`. Its hand checks: the soft cross-entropy gradient against finite differences, mixup and CutMix on two tiny pictures, a one-pixel shift, and the calibration error of four predictions. [Exercise output](day196_exercise_run_output.txt)

![One training step with mixup or CutMix](mixup_cutmix_diagram.png)
![Mixed pictures, choosing alpha, accuracy, reliability, occlusion and more data](mixup_cutmix_results.png)

## Day 197 — ViT intuition: an image as a sequence of patches
[`day197_patch_embeddings.py`](day197_patch_embeddings.py) builds the first stage of a vision transformer: cut a digit into p x p patches (`patchify`, no loops), turn each into 64 numbers with one shared matrix (`PatchEmbed`), and add a position vector (none, a fixed sine-cosine table, or a learned table). Before attention (Day 198), the tokens go through a small network one by one and are averaged: a bag of patches. 10,000 MNIST digits, 15 passes; choices on validation digits 0–4,999, results on 5,000–9,999.

- **A patch embedding is a convolution** with kernel = stride = patch side: the largest gap between the two was 7.2e-07. And 0.644 of the 4 x 4 patches hold no ink at all.
- **Positions matter:** no positions 0.6616, fixed sine-cosine 0.7728, learned 0.9188 (Day 196's CNN: 0.9756).
- **Shuffle tests:** shuffling each digit's patches left the no-position network exactly where it was (0.6616, scores moved at most 5.7e-06) and sank the learned-position one to 0.2456 and the CNN to 0.1046. One fixed scramble used for training and testing cost the bag of patches almost nothing (0.9182) and the CNN a little (0.9640).
- **The learned positions rebuilt the grid:** grid neighbours ended up 0.285 similar on average against 0.058 for positions three or more apart (random start: -0.001). Trained on scrambled digits, the table showed the real grid once its rows were put back where their patches came from (0.299).
- **Patch size:** 2 → 0.8922, 4 → 0.9188, 7 → 0.9482, 14 → 0.9672. Bigger patches won because a bag of patches cannot combine patches; it says little about ViTs.

Study guide: [`day197_patch_embeddings_complete_guide.pdf`](day197_patch_embeddings_complete_guide.pdf) · Syntax walkthrough: [`day197_syntax_line_by_line.pdf`](day197_syntax_line_by_line.pdf) · [Run output](day197_run_output.txt)

Exercise: [`day197_exercise.py`](day197_exercise.py) holds `patchify`, `unpatchify`, `PatchEmbed`, `PosEmbed`, `FixedPos`, `sincos_2d`, `TokenDense`, `MeanPool`, `patch_net` and `shuffle_patches`. Its hand checks: a 4 x 4 image cut into 2 x 2 patches, the embedding against a convolution, a gradient check, mean pooling ignoring order, and the fixed table at position (0, 0). [Exercise output](day197_exercise_run_output.txt)

![The first stage of a vision transformer](patch_embedding_diagram.png)
![Patches, shuffles, positions learned and patch size](patch_embedding_results.png)
