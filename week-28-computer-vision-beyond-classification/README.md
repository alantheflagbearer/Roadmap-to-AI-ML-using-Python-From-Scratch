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
