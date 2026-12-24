# Crack inspection

Finds cracks in video of a concrete wall, counts each one once, measures it in millimetres, and reports what changed since the last visit.

![The second visit, with each crack measured and compared with the first](output/second_visit.png)

I worked on crack detection for ageing structures at a start-up. That code, footage and model belong to the company, so nothing here comes from them. This is a separate rebuild from December 2026 that runs on a simulated wall, where the true size of every crack is known.

## How it works

1. **Detect.** A detector marks crack pixels in each frame. There are two to choose from: a simple threshold that needs no training, and a small YOLO segmentation model.
2. **Line the frames up.** The same crack shows up in many frames. Measuring how far the camera moved puts every frame on one map of the wall.
3. **Vote.** A pixel counts as crack only if at least half of the frames that saw it agree, so a false alarm in a single frame drops out.
4. **Measure.** Each crack is thinned to a line to get its length. Its area divided by its length gives the average width.
5. **Compare.** Cracks are matched by position between two visits and labelled unchanged, longer, wider or new.

## Results

Both detectors inspected the same simulated wall twice. Seven cracks were visible on the second visit, along with four joints between panels, which are thin and dark but are not cracks.

| Second visit | Threshold | YOLO |
|---|---|---|
| Cracks found, of 7 | 7 | 7 |
| Joints mistaken for cracks, of 4 | 4 | 0 |
| Average error in length | 6% | 4% |
| Average error in width | 0.7 mm too wide | 0.7 mm too wide |

With the YOLO model, all four real changes were found and no others were reported:

| Change | True | Measured |
|---|---|---|
| Crack 2 grew longer | 70 mm | 73 mm |
| Crack 5 grew longer | 80 mm | 86 mm |
| Crack 6 grew wider | 1.0 mm | 0.9 mm |
| Crack 4 is new | 100 mm long | 102 mm long |

**What I learned:** a single width reading is unreliable, because blurred edges count as crack and add about 0.7 mm. The error is nearly the same on both visits, so it cancels out when they are compared. Growth is easier to measure than size.

## Run it

```bash
pip install -r requirements.txt
python demo.py        # threshold detector, about 10 seconds
```

To use the YOLO model, train it first. That takes about 15 minutes on a 4-core CPU, and the 160 training pictures are drawn by the script.

```bash
pip install ultralytics
python train_yolo.py
python demo.py --weights runs/crack/weights/best.pt
```

`pytest` runs the tests.

## Limitations

- Everything here is simulated. Real walls have shadows, stains, plants and repairs, so the model would need real, labelled pictures before anyone relied on it.
- The results come from one wall, which was not used in training but was drawn by the same code as the training pictures.
- The camera is assumed to move sideways at a fixed distance. Real footage would also need correction for angle and scale.
