# Week 28: Computer Vision Beyond Classification (Days 189–195)

A classifier says which class a whole image belongs to. Week 28 asks more of a picture: where each object is (detection, with boxes), which class every pixel belongs to (semantic segmentation), which object every pixel belongs to (instance segmentation), and which other images look like it (retrieval by embeddings). The data is built from real handwritten digits (MNIST): scenes of 64 x 64 pixels holding 1 to 4 digits at random sizes and places, so every box and every pixel's label is exact. Days 189–194 each get the full-depth lesson plus a short `dayNN_exercise.py` holding that day's part, and Day 195 adds retrieval and uses every part in one build, on test scenes made from MNIST's test digits and read once. Everything is NumPy on the CPU. See [`full_syllabus_days_1_365.md`](../full_syllabus_days_1_365.md) for the week's plan.

## Day 189 — Object detection intuition: what is in the picture, and where
[`day189_object_detection.py`](day189_object_detection.py) builds the week's data: 64 x 64 scenes of real MNIST digits, 1 to 4 per scene at random sizes and places, with stroke fragments and noise. Because the digits are placed by the script, every box and every pixel's label is exact. Digits 0–49,999 make training scenes, 50,000–59,999 validation scenes; MNIST's test digits are kept for Day 195.

- **The scenes:** boxes are taller than wide (median 14 x 18 pixels), and only 0.066 of pixels belong to a digit. Corners [x1, y1, x2, y2] and centre-and-size [cx, cy, w, h] convert exactly (largest change 0.0 over 10,013 boxes).
- **One digit, what and where:** one network outputs 10 digit scores and 4 box numbers. Its box error fell to 4.12 pixels against 9.50 for the average box; with the box loss its digit accuracy reached 0.830, against 0.793 trained on the digit alone (one seed each).
- **Shown two digits:** the same network still gives one box; its centre was closer to the midpoint than to either digit in 0.565 of scenes, and its box was 1.50 times one digit's size. A fixed output cannot hold a varying number of objects.
- **Sliding windows:** a crop classifier (0.928 on validation crops) run on 1,109 windows per scene at 7 sizes found 0.996 of the digits above a score of 0.5, but each digit drew 24.1 correct hits, plus 52.6 other hits per scene; at 0.99, still 13.0 per digit. Day 190's IoU and NMS are needed.
- **FastConv:** Day 136's convolution rebuilt with one-copy patches gives the same answers and is faster; every network this week uses it. A first draft with Day 136's Conv and twice the channels was too slow to train.

Study guide: [`day189_object_detection_complete_guide.pdf`](day189_object_detection_complete_guide.pdf) · Syntax walkthrough: [`day189_syntax_line_by_line.pdf`](day189_syntax_line_by_line.pdf) · [Run output](day189_run_output.txt)

Exercise: [`day189_exercise.py`](day189_exercise.py) holds the scene generator, the box helpers, `FastConv`, the training loop, the crop classifier and the sliding windows. Its hand checks: resizing and cropping a 2 x 2 array, a tight box, box formats, FastConv against Day 136's Conv, the cross-entropy gradient against finite differences, window labels, and 100 windows of side 28. [Exercise output](day189_exercise_run_output.txt)

![Classification, localisation and detection, and the sliding-window detector](detection_diagram.png)
![Scenes with boxes, one digit's what and where, two digits, and sliding-window hits](detection_results.png)

## Day 190 — IoU and non-max suppression: one box per object, and how to score a detector
[`day190_iou_nms.py`](day190_iou_nms.py) builds IoU, greedy non-max suppression (within each class or across classes), soft-NMS, matching and average precision, and runs them on Day 189's sliding-window hits (rebuilt with the same seeds: 160 windows above 0.05 per scene). Every setting is chosen on validation scenes 0–249 and reported on scenes 250–499.

- **IoU is relative:** the same 2-pixel shift leaves an 8-pixel box at IoU 0.600 and a 32-pixel box at 0.882. Square windows cap what can be found: the best window per digit reaches a median IoU of 0.705, and only 0.378 of digits have any window at 0.75; digits more than twice as tall as wide reach a median of 0.407.
- **NMS:** before it, 108.9 boxes above 0.5 per scene and mAP@0.5 0.147. The threshold sweep peaked at 0.7 (across classes); on the reported scenes that gave mAP@0.5 0.218, still 2.81 correct boxes per digit. A strict 0.3 left 5.7 boxes per scene but a lower mAP@0.5 of 0.184.
- **Why NMS could not do more:** the most confident window was the best-placed one for only 0.064 of digits (median IoU 0.450 against 0.692). NMS trusts the top score, so with these scores it keeps badly placed boxes.
- **Average precision:** mAP@0.5 0.218 but mAP@0.75 only 0.007; digit 1, the narrowest, scored an AP of 0.01.
- **Soft-NMS, and a first-draft finding:** the sigma sweep twice peaked at the edge of its range in earlier drafts before being widened to a million. It peaks at sigma 1024 (0.243 on scenes 0–249, against 0.213 for hard NMS and 0.154 for none), and even at sigma 1e+06, where a box keeps 0.9999992 of its score, mAP stays at 0.200. 0.157 of raw windows score 0.999 or more, and AP depends only on order, so the gain comes from re-ranking saturated scores. Reported: 0.265 against 0.218.

Study guide: [`day190_iou_nms_complete_guide.pdf`](day190_iou_nms_complete_guide.pdf) · Syntax walkthrough: [`day190_syntax_line_by_line.pdf`](day190_syntax_line_by_line.pdf) · [Run output](day190_run_output.txt)

Exercise: [`day190_exercise.py`](day190_exercise.py) holds `iou`, `nms`, `nms_by_class`, `soft_nms`, `match`, `average_precision` and `mean_ap`. Its hand checks: four IoUs, NMS on three boxes, two classes kept apart, one soft-NMS decay (0.2097), a greedy match, and two AP values (0.8333 and 0.6667). [Exercise output](day190_exercise_run_output.txt)

![IoU, greedy non-max suppression and average precision](iou_nms_diagram.png)
![Best window IoU by digit shape, before and after NMS, the threshold sweep, precision-recall, and soft-NMS by sigma](iou_nms_results.png)

## Day 191 — A simplified YOLO-style detector: every object in one pass
[`day191_yolo_detector.py`](day191_yolo_detector.py) divides each 64 x 64 scene into an 8 x 8 grid. The cell holding a digit's centre answers for it with an objectness score, a box of any shape (centre offset, and log width and height relative to 20 pixels) and the digit, all from one network pass; Day 190's NMS and mAP clean up and score the result. Settings are chosen on validation scenes 0–249 and reported on 250–499, the scenes Day 190 reported on.

- **The grid:** only 0.039 of cells hold a digit (so empty cells are weighted 0.5), and only 3 of 19,888 training digits lost their cell to a larger one. Encoding and decoding round-trip exactly (smallest IoU 1.0000).
- **Training while watching:** mAP@0.5 on scenes 0–249 peaked at 0.885 after pass 10 and ended at 0.858, so the network from pass 10 is kept.
- **Against the sliding windows, same scenes:** mAP@0.5 0.860 (Day 190: 0.218) and mAP@0.75 0.607 (Day 190: 0.007). The NMS threshold barely mattered, because the grid leaves only 4.6 candidates per scene. The training data differ (8,000 scenes against crops from 4,000), so part of the gap may come from that.
- **Day 190's two problems, gone:** the most confident box is the best placed for 0.881 of digits (windows: 0.064), and digits more than twice as tall as wide get a median IoU of 0.749 (best square window: 0.410).
- **Crowding, three causes separated:** more digits than training showed lowered mAP@0.5 to 0.701. In overlapping scenes, digits whose centre shares a cell were found 0.273 of the time, against 0.374 for equally close digits in another cell: that difference is the grid's own limit of one digit per cell.

Study guide: [`day191_yolo_detector_complete_guide.pdf`](day191_yolo_detector_complete_guide.pdf) · Syntax walkthrough: [`day191_syntax_line_by_line.pdf`](day191_syntax_line_by_line.pdf) · [Run output](day191_run_output.txt)

Exercise: [`day191_exercise.py`](day191_exercise.py) holds `sig`, `yolo_net`, `encode`, `yolo_loss`, `decode` and `detect`. Its hand checks: one box's targets, a collision, decoding a box back to [10, 20, 30, 50], the loss's gradient against finite differences (largest relative error 4.5e-09) and the network's output shape. [Exercise output](day191_exercise_run_output.txt)

![The YOLO-style detector end to end](yolo_diagram.png)
![The grid, training, detections, IoU by digit shape, an overlapping scene, and digits found by neighbourhood](yolo_results.png)

## Day 192 — Semantic segmentation: a class for every pixel
[`day192_semantic_segmentation.py`](day192_semantic_segmentation.py) gives every pixel of each 64 x 64 scene one of 11 classes (background, or one of the ten digits). It scores the maps by mean IoU over the classes, compares classifiers of single k x k patches with a small fully convolutional network (FCN), and measures what the FCN's coarse 8 x 8 map costs. Settings are chosen on validation scenes 0–249 and reported on 250–499.

- **Pixel accuracy misleads:** 0.9342 of training pixels are background, so answering "background" everywhere scores pixel accuracy 0.9367 but mean IoU only 0.0852.
- **Context is the whole story for a patch classifier:** mean IoU on scenes 0–249 rose from 0.0945 for single pixels to 0.3037 for 33 x 33 patches.
- **The imbalance trap:** with plain pixel cross-entropy the FCN first learned all-background (mean IoU 0.086 after one pass). Weighting classes by 1 / sqrt(share) gave, on the reported scenes, mean IoU 0.4120 against 0.3433, at lower pixel accuracy (0.9217 against 0.9455).
- **FCN against patches:** mean IoU 0.4120 against 0.3087, and it names digits far better (wrong digit 0.105 of digit pixels, against 0.422). The patch classifier draws sharper outlines: 0.646 of edge pixels right, against 0.515.
- **The coarse map is the limit:** 8 x 8 maps fitted to the answers themselves reached only mean IoU 0.5088 after 300 steps; 16 x 16 maps 0.6973 and 32 x 32 maps 0.9441. These are estimates, since the fit was still improving. Day 193's U-Net brings the finer maps back.

Study guide: [`day192_semantic_segmentation_complete_guide.pdf`](day192_semantic_segmentation_complete_guide.pdf) · Syntax walkthrough: [`day192_syntax_line_by_line.pdf`](day192_syntax_line_by_line.pdf) · [Run output](day192_run_output.txt)

Exercise: [`day192_exercise.py`](day192_exercise.py) holds `Upsample`, `fcn_net`, `class_weights`, `pixel_ce`, `segment`, `confusion` and `seg_metrics`. Its hand checks: a 2 x 2 upsample, backward as the transpose of forward, a confusion table's accuracy and IoU, class weights, the loss's gradient against finite differences (largest relative error 1.7e-08) and the network's output shape. [Exercise output](day192_exercise_run_output.txt)

![The FCN end to end](segmentation_diagram.png)
![Answer and two predicted maps, mean IoU by patch size, the imbalance trap, and maps fitted to the answers](segmentation_results.png)

## Day 193 — A simplified U-Net: putting the detail back
[`day193_unet.py`](day193_unet.py) builds a U-Net from scratch: an encoder that shrinks each 64 x 64 scene to 8 x 8, a decoder that grows it back with Day 192's bilinear upsampling and learned 3 x 3 convolutions, and skip connections that join a copy of the encoder's map at each size. It is trained exactly like Day 192's FCN (same scenes, weighted loss and settings) next to the FCN and the same encoder-decoder without skips. Settings are chosen on validation scenes 0–249 and reported on 250–499.

- **The skips make the difference:** mean IoU 0.6869 for the U-Net, 0.4553 without skips and 0.4120 for the FCN, with pixel accuracy 0.9798. That is above Day 192's estimate for any 8 x 8 map (0.5088), because the U-Net does not answer from an 8 x 8 map.
- **Where:** on edge pixels the U-Net was right 0.819 of the time, against 0.534 without skips and 0.515 for the FCN. Three or more pixels from a boundary all three were nearly perfect. The thinnest digit, 1, rose to IoU 0.599.
- **Not what:** digit pixels given the wrong digit stayed at 0.122 (FCN 0.105). That is now the main error: the skips carry position, not identity.
- **What each skip carries:** cutting the trained U-Net's 32 x 32 copy dropped mean IoU to 0.2048; cutting the 16 x 16 copy only to 0.6300. Cutting the scene's own copy changed little (0.6931).
- **Not the seed:** the skips' gain was 0.2316 and 0.2384 over two seeds, against a seed-to-seed spread of at most 0.0109. Both decoders were still improving at their last pass, and the U-Net took 71 s per pass against the FCN's 11.

Study guide: [`day193_unet_complete_guide.pdf`](day193_unet_complete_guide.pdf) · Syntax walkthrough: [`day193_syntax_line_by_line.pdf`](day193_syntax_line_by_line.pdf) · [Run output](day193_run_output.txt)

Exercise: [`day193_exercise.py`](day193_exercise.py) holds `UNet` and `boundary_distance`. Its hand checks: the output shape, the number of weights with and without skips (115,515 and 103,851), the backward pass against finite differences in every layer (largest relative error 3.7e-09), a cut skip, and the distances on a 7 x 7 map. [Exercise output](day193_exercise_run_output.txt)

![The U-Net end to end](unet_diagram.png)
![Answer and three networks' maps, training, accuracy by distance from a boundary, skips cut, and two seeds](unet_results.png)

## Day 194 — Instance segmentation: which pixels, and which object
[`day194_instance_segmentation.py`](day194_instance_segmentation.py) turns the week's networks into separate objects, a mask and a digit each, in two ways: group the Day 193 U-Net's class map into connected regions (semantic first), or take Day 191's boxes best first and fill each with the U-Net's digit pixels (detect first, the idea behind Mask R-CNN). Objects are scored by panoptic quality (PQ), which matches objects at IoU above 0.5. Settings are chosen on validation scenes 0–249 and reported on 250–499, and every method is run again on 500 crowded scenes where every digit is the same and digits often touch.

- **What a class map cannot say:** grouping the *true* class map into regions scored PQ 0.9719 on ordinary scenes, where 0.020 of digits touch one of their own class. On the crowded scenes (0.481 touching) the same perfect map, grouped, fell to PQ 0.6744, with 545 digits missed: touching digits of one class become one region.
- **Semantic first:** regions of the U-Net's map, dropping regions under 40 pixels (chosen on scenes 0–249 from 0 to 120), reached PQ 0.6779. Keeping every speck gave 842 extra objects on scenes 0–249.
- **Detect first:** boxes filled with the U-Net's pixels reached PQ 0.6837; a box alone as the mask only 0.0227, because a digit's ink fills only part of its box.
- **Crowded scenes:** boxes x U-Net PQ 0.5624 against 0.4516 for regions, with 998 objects right, more than the 984 that grouping a perfect class map found. With perfect parts, true boxes filled with the true class map reached PQ 0.8825. The detector's own boxes with the true map reached 0.6687: with a detector trained on ordinary scenes (mAP@0.5 0.763 on the crowded ones), the boxes are the limit.

Study guide: [`day194_instance_segmentation_complete_guide.pdf`](day194_instance_segmentation_complete_guide.pdf) · Syntax walkthrough: [`day194_syntax_line_by_line.pdf`](day194_syntax_line_by_line.pdf) · [Run output](day194_run_output.txt)

Exercise: [`day194_exercise.py`](day194_exercise.py) holds `components`, `from_semantic`, `from_boxes`, `pq_add` and `pq`. Its hand checks: regions of a 4 x 4 map with 8 and 4 neighbours (4 and 5), small regions dropped, two overlapping boxes (100 and 75 pixels), a box limited to the class map, and one scene's PQ (0.4167). [Exercise output](day194_exercise_run_output.txt)

![Two routes from pixels to separate objects](instance_diagram.png)
![One crowded scene's objects by three methods, settings chosen on scenes 0-249, PQ on ordinary and crowded scenes, and right, extra and missed objects](instance_results.png)

## Day 195 — Image retrieval with embeddings, and the week's build on test scenes
[`day195_retrieval_build.py`](day195_retrieval_build.py) adds the week's last idea, finding images that look alike by comparing embeddings (vectors) with cosine similarity, and then uses every part of Days 189–194 once on test scenes made from MNIST's test digits. It has no exercise file: it imports the six parts rather than pasting them. Settings were chosen on validation scenes 0–249 and fixed before the test scenes were made.

- **Which embedding finds the same digit:** each digit crop searches the other crops of its half for the same digit. On scenes 250–499 the raw pixels reached mAP 0.364, an untrained network 0.268, the Day 189 classifier's 64 hidden features 0.734 and its 11 scores 0.798. The 11 scores were chosen on scenes 0–249 (mAP 0.829 against 0.779).
- **What "similar" means:** a second test draws each of 500 digits twice and asks whether its twin comes first. Framed alike, pixels found the twin first most often (0.698 against 0.679 for the 64 features). With crops shifted by up to 0.12 of their side, the twin's median rank was 247 for pixels and 19 for the 11 scores, though even then the twin was in the top ten only 0.354 of the time. A trained embedding keeps what it was trained to keep, the digit, not the exact drawing.
- **The build:** on validation scenes the build reproduced Days 191, 193 and 194 exactly. On the test scenes the detector reached mAP@0.5 0.868, the U-Net mean IoU 0.7158, boxes x U-Net PQ 0.6994 and retrieval mAP 0.819 (0.797 among the 1140 objects the detector found). On test crowded scenes boxes x U-Net reached PQ 0.5649 and regions 0.4754, so Day 194's crowded-scene limit appeared again on new scenes. No test number differed from its validation number by more than 0.043.

Study guide: [`day195_retrieval_build_complete_guide.pdf`](day195_retrieval_build_complete_guide.pdf) · Syntax walkthrough: [`day195_syntax_line_by_line.pdf`](day195_syntax_line_by_line.pdf) · [Run output](day195_run_output.txt)

![Week 28's parts end to end, on test scenes read once](retrieval_build_diagram.png)
![Nearest neighbours by pixels and by the classifier's scores, retrieval by embedding, twin search under shifts, a test scene's boxes and objects, and every part on validation against test scenes](retrieval_build_results.png)
