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

## Day 198 — A vision transformer from scratch
[`day198_vit.py`](day198_vit.py) puts Day 197's patch tokens through transformer blocks built from Week 12's parts: a class token in front, pre-norm blocks of multi-head self-attention and a GELU MLP, each with its skip, and the class token's output read out. The whole network's backward pass agrees with finite differences (largest relative gap 1.7e-06). It is trained on Day 47's junction pictures (count the arms) and on 10,000 MNIST digits; choices on validation digits 0–4,999, results on 5,000–9,999.

- **Junctions, 200 training pictures:** the ViT memorised (training 0.9350, test 0.3250) against 0.7750 for both of Day 47's CNNs. **With 2,000 pictures** and the same number of steps it reached 0.9125 on test. The CNNs were not retrained on 2,000, so this shows only that the ViT needed the data.
- **MNIST:** pre-norm with a class token 0.9306, mean of the tokens 0.9326, Day 197's bag of patches 0.9188: attention between patches helped. Day 78's post-norm block reached 0.9468, but it also differs in its activation, starting weights, final norm and precision, on one seed, so this does not show post-norm is better.
- **A speed trap:** dividing by `np.sqrt(16)` (a float64 number) silently turned the whole float32 network into float64 and made it 2–3 times slower; `16 ** 0.5` keeps float32.
- **Where the class token looks:** on MNIST, patches with ink are 0.328 of all and got 0.579 of its attention. On junctions, arm patches are 0.140 of all; the 2,000-picture ViT put 0.409 of its attention on them, the 200-picture one only 0.079. Attention maps of a network that has not learned show nothing.
- **How far each layer looks:** 3.49, 3.52, 3.49, 3.45 patches on MNIST against 3.61 for even attention: these small ViTs did not learn the locality a CNN starts with (averaged over heads).

Study guide: [`day198_vit_complete_guide.pdf`](day198_vit_complete_guide.pdf) · Syntax walkthrough: [`day198_syntax_line_by_line.pdf`](day198_syntax_line_by_line.pdf) · [Run output](day198_run_output.txt)

Exercise: [`day198_exercise.py`](day198_exercise.py) holds `LayerNorm`, `MHSA`, `GELU`, `Residual`, `PostBlock`, `ClsToken`, `TakeCls`, `vit`, `as_f64` and `grad_gap`. Its hand checks: the attention layer against Day 78's attention function (gap 2.2e-16) and gradient checks of two tiny ViTs, one of each order and pooling. [Exercise output](day198_exercise_run_output.txt)

![A vision transformer](vit_diagram.png)
![Attention on junctions and digits, step sizes, test accuracy, MNIST variants and attention distance](vit_results.png)

## Day 199 — CNN vs ViT: honest tradeoffs
[`day199_cnn_vs_vit.py`](day199_cnn_vs_vit.py) puts Day 196's CNN and Day 198's ViT, of similar size (109,562 and 137,994 numbers), side by side on MNIST: cost, how much data each needs (1,000 to 30,000 training digits, every run seeing 150,000 examples), whether Day 196's 2-pixel shift helps one more, and digits moved sideways by 1–4 pixels. Settings fixed before the run; best pass on validation digits 0–4,999, results on 5,000–9,999; one seed, step size not tuned per model.

- **Cost:** the ViT did 14.3 x the multiply-adds (7,884,416 against 552,576 per digit) and took 40.2 x the time per digit.
- **Data:** the CNN won at every size, and the gap shrank: 1,000 digits 0.9272 against 0.8218, 3,000 0.9584 / 0.8904, 10,000 0.9780 / 0.9306, 30,000 0.9808 / 0.9468. The ViT needed between 3,000 and 10,000 digits to pass what the CNN reached with 1,000. At 30,000 both had only 5 passes.
- **Augmentation:** the shift helped the ViT about twice as much with 1,000 digits (+0.0786 against +0.0388), and not the CNN with 10,000 (-0.0008); it did not close the gap.
- **Moved digits:** neither network was shift-proof. Moved 4 pixels, the CNN fell to 0.4410 and the ViT to 0.4506: the CNN's convolutions move with the digit, but its dense head does not. Trained with the shift: 0.8912 and 0.8204.

Study guide: [`day199_cnn_vs_vit_complete_guide.pdf`](day199_cnn_vs_vit_complete_guide.pdf) · Syntax walkthrough: [`day199_syntax_line_by_line.pdf`](day199_syntax_line_by_line.pdf) · [Run output](day199_run_output.txt)

Exercise: [`day199_exercise.py`](day199_exercise.py) holds `n_params`, `macs`, `translate`, `consistency` and `time_per_image`. Its hand checks: multiply-adds of a tiny convolution, dense layer, patch embedding and attention layer against counts by hand, and a pixel moved by `translate`. [Exercise output](day199_exercise_run_output.txt)

![Two ways to read a digit](cnn_vs_vit_diagram.png)
![Accuracy against data, NLL, training curves, moved digits and cost](cnn_vs_vit_results.png)

## Day 200 — SimCLR: learning without labels
[`day200_simclr.py`](day200_simclr.py) pretrains Day 196's CNN (without its last layer, 64 features) on the 50,000 MNIST training digits with no labels: two random views of each digit (crop, ink, noise), a projection head, and the NT-Xent loss written by hand and gradient-checked. Then 100, 1,000 or 10,000 labelled digits are used four ways. Choices on validation digits 0–4,999, results on 5,000–9,999; one seed.

- **Pretraining helped most when labels were few:** with 100 labels a linear layer on SimCLR features reached 0.8954, against 0.8142 for the CNN from scratch and 0.5824 for a linear layer on random features. With 10,000 labels, fine-tuned 0.9782 against scratch 0.9770: the advantage was gone.
- **The pretext task was not a safe guide:** the lowest temperature (0.1) found twins best (0.885 against 0.716 at temperature 1) but its nearest-neighbour vote fell from 0.887 to 0.869. Temperature 1 was chosen by the vote (0.891 against 0.890 at 0.3, within noise).
- **Before the head beats after it:** 0.9440 against 0.9296 (1,000 labels, linear layer), as the paper found.
- **The views are the lesson:** without crops the twin task became trivial (twin nearest 0.997) and the features got worse (0.9262).
- **Caveat:** the fine-tuned and from-scratch networks pick their best pass on 5,000 labelled validation digits, which a real 100-label project would not have.

Study guide: [`day200_simclr_complete_guide.pdf`](day200_simclr_complete_guide.pdf) · Syntax walkthrough: [`day200_syntax_line_by_line.pdf`](day200_syntax_line_by_line.pdf) · [Run output](day200_run_output.txt)

Exercise: [`day200_exercise.py`](day200_exercise.py) holds `views`, `nt_xent`, `encoder`, `proj_head`, `train_simclr`, `features`, `linear_probe` and `knn_acc`. Its hand checks: the NT-Xent gradient against finite differences (gap 1.7e-10), the loss for perfect pairs and for identical projections (log 7), an unchanged view, and a nearest-neighbour vote. [Exercise output](day200_exercise_run_output.txt)

![One SimCLR step](simclr_diagram.png)
![Views, pretraining at three temperatures, few labels, ablations and the features](simclr_results.png)

## Day 201 — Transfer learning with a pretrained ResNet-18
[`day201_transfer_learning.py`](day201_transfer_learning.py) reuses Microsoft's ResNet-18, trained on ImageNet, on CIFAR-10 in PyTorch (weights and pictures cached outside the repo). The 50,000 training pictures are shuffled once: the first 100, 1,000 or 5,000 are labelled, 2,000 others (A) are used for every choice, and results are reported on CIFAR test pictures 0–4,999 (R); test pictures 5,000–9,999 are kept for Day 202. One seed.

- **Input size mattered as much as the method:** frozen features with one linear layer (5,000 labels) gave 0.5560 on A at CIFAR's own 32 x 32 and 0.8275 when enlarged to 224 x 224 (0.8248 on R), at 48 times the cost per picture.
- **Pretraining did most of the work:** with 1,000 labels, frozen features 0.7970 and fine-tuning 0.8086, against 0.3652 for the same network from scratch on the same budget (10,000 examples seen) and 0.3144 for a linear layer on random features.
- **Fine-tuning needs enough labels:** with 100 labels it was below the frozen features (0.5614 against 0.6674); with 5,000 it was above (0.8708 against 0.8248).
- **Freezing stages 1–3 did not pay:** stage 4 plus the last layer (75% of the numbers) reached 0.7842, below both the whole network and the last layer alone; likely reasons are discussed in the guide, not tested.
- **Caveats:** from scratch with 10,000 examples seen is a short budget (2 passes with 5,000 labels), so it says little about what a ResNet trained for long could do; step sizes not tuned; no augmentation; the best check uses 2,000 labelled A pictures.

The 5,000-label fine-tuned network is saved outside the repo (44.8 MB) for Day 202.

Study guide: [`day201_transfer_learning_complete_guide.pdf`](day201_transfer_learning_complete_guide.pdf) · Syntax walkthrough: [`day201_syntax_line_by_line.pdf`](day201_syntax_line_by_line.pdf) · [Run output](day201_run_output.txt)

Exercise: [`day201_exercise.py`](day201_exercise.py) holds `cifar`, `norm_stats`, `to_input`, `load_resnet`, `batches`, `features`, `scores`, `accuracy`, `n_trainable` and `finetune`. Its hand checks: normalising a white pixel (2.2489), a flat picture staying flat when enlarged, the new last layer's 5,130 numbers, the map sides 56, 56, 28, 14, 7 at 224, and only the last layer free. [Exercise output](day201_exercise_run_output.txt)

![What is reused and what is new](transfer_diagram.png)
![ImageNet's guesses, input size, few labels, training, how much to fine-tune, per class](transfer_results.png)

## Day 202 — Grad-CAM, and the Week 29 build
[`day202_gradcam_build.py`](day202_gradcam_build.py) adds Grad-CAM (written by hand in NumPy for Day 196's CNN, and with a PyTorch forward hook for Day 201's ResNet-18) and tests it by erasing what it points at. Then it imports the week's parts from `day196_exercise.py` to `day201_exercise.py`, rebuilds each day's model with its own settings, and runs them once on MNIST's 10,000 test digits and on CIFAR-10's test pictures 5,000–9,999, which no earlier day opened. No exercise file: this is the build.

- **Grad-CAM by hand is right:** the rebuilt CNN scored 0.9824 on R, exactly Day 196's seed-0 result, and its gradient matched finite differences (largest relative gap 4.7e-07). Maps for the answer and the runner-up class correlated only 0.268: they are class-specific.
- **Faithful among the ink:** erasing 10% of the pixels where Grad-CAM pointed inside the digit left 0.3330 accuracy, against 0.6530 for 10% of the ink chosen at random (1,000 R digits). Over all pixels its coarse 7 x 7 map also covers empty background, so it did less damage (0.7560).
- **Looking right is not being right:** an untrained network's maps correlated 0.584 with the ink, more than the trained network's (0.247); the erasing test, not the picture, shows the map is about the network.
- **On photos too:** on Day 201's ResNet-18, setting 10% of pixels to the average colour where Grad-CAM pointed left 0.5770, against 0.6500 at random and 0.6670 from the centre outwards (1,000 CIFAR-10 test pictures).
- **The build, on test pictures read once:**

| Model | R on its day | test |
|---|---|---|
| CNN (Day 196) | 0.9768 | 0.9747 |
| CNN + shift (Day 196) | 0.9824 | 0.9808 |
| ViT + shift (Day 199) | 0.9450 | 0.9354 |
| SimCLR, 100 labels (Day 200) | 0.8954 | 0.8783 |
| CNN from scratch, 100 labels (Day 200) | 0.8142 | 0.7785 |
| ResNet-18 fine-tuned, CIFAR-10 (Day 201) | 0.8708 | 0.8730 |

  Every MNIST model was a little lower on test (0.2 to 3.6 points) and the ranking did not change. Moved 4 pixels, the shift-trained CNN kept 0.9054 and the ViT 0.8192. Grad-CAM erasing held on test digits (0.7015 against 0.8863 at random, 5% of the ink).
- **Caveats:** one seed; only the CNN was checked to reproduce its day exactly; erasing makes pictures the networks never saw, which the random-erasing comparison controls for only in part.

Study guide: [`day202_gradcam_build_complete_guide.pdf`](day202_gradcam_build_complete_guide.pdf) · Syntax walkthrough: [`day202_syntax_line_by_line.pdf`](day202_syntax_line_by_line.pdf) · [Run output](day202_run_output.txt)

![Grad-CAM: one forward and one backward pass](gradcam_diagram.png)
![Grad-CAM maps, erasing tests on digits and photos, the build and moved digits](gradcam_build_results.png)
