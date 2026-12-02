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
