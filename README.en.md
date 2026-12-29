# SpotCV

[한국어](README.md) | **English**

**Register an object from a single photo, then find it anywhere.** A general-purpose recognition library with no training, no GPU and no model files. Just numpy and OpenCV.

![Registered objects found on other backgrounds, at other sizes and angles](docs/images/recognize.jpg)

```bash
pip install git+https://github.com/HSU-LEE/SpotCV
```

```python
import spotcv
from spotcv import datasets

rec = spotcv.Recognizer()
rec.learn("tea", datasets.load("product").image)       # one photo is enough

image = datasets.load("shelf").image                   # another background, other sizes and angles
found = rec.detect(image)
for d in found:
    print(d.label, d.score, d.center, d.angle)

spotcv.write("found.jpg", found.draw(image))
```

With your own pictures, tell it where the object is with a box, a polygon, a mask, or a photo of the empty background:

```python skip
rec.learn("cup", "cup.jpg", box=(410, 120, 180, 220))  # x, y, w, h
rec.save("my_things")                                  # later: Recognizer.load("my_things")
```

## What is inside

| | |
|---|---|
| **Recognise registered objects** | `Recognizer().learn(name, photo)`, then `.detect(image)` |
| **Find things without registering** | `detect(image, "color", "shape", "line", "code", "marker")`, `MotionDetector`, `TemplateDetector` |
| **Video** | `Pipeline(...).run("video.mp4")`, `Tracker`, `LineCounter`, `ZoneCounter`, `Heatmap`, `SpeedMeter` |
| **Pairs of pictures** | `match`, `align`, `difference` (spot the change), `stitch` (panorama) |
| **Camera and coordinates** | `Camera.calibrate`, `PlaneMap` (px to mm), `scan` (flatten documents) |
| **Picture search** | `ImageIndex`: similar and duplicate pictures |
| **Enhance and check** | `enhance`, `quality`, `evaluate` |

Every detector returns the same `Detection` objects in a `Results` list, so drawing, filtering, tracking and JSON export work the same way everywhere. Write your own detector and it plugs in too.

## How well does it work

Share of objects found in **real, cluttered photos** of scenes never used for registration, when a registered side is visible. Each object was registered from at most 5 photos with nothing but a box.

| Real photos | SpotCV | Plain OpenCV (SIFT + homography) |
|---|---|---|
| Printed objects (YCB-Video, 400 photos) | **79%** | 53% |
| Untextured objects (YCB-Video, 400 photos) | **39%** | 0% |
| A dataset never used for tuning (HOPE, 28 objects) | **65%** | 15% |
| Answers with the right name (YCB-Video / HOPE) | **99.9% / 98.9%** | 36% / 49% |

Untextured objects are still a weak spot, and an unregistered sibling product that differs only in its wording can be mistaken for the registered one. `Recognizer` takes 0.4 to 1.3 s per picture on one CPU core, so it is not a real-time video detector; colour, code, marker and motion detection are fast enough for video. Method, conditions and failure cases: [benchmarks](docs/benchmarks.md) (Korean).

## What it does not do

- It finds **that very object** (or an identical one), not a category such as "any cup". For categories you need a neural network; feed its output into `Detection` and the rest of SpotCV still applies.
- It cannot find a side that was never photographed. Register several sides.
- Transparent, mirror-like and deforming objects (clothes, bags) are hard.
- It prefers a miss to a wrong answer: when unsure, it says nothing.

The guides, the API reference and all error messages are in Korean for now; the code and names are English. Start with the [quick start](docs/quickstart.md), the [examples](examples/README.md) or the [API reference](docs/api/core.md).

## License

[Apache-2.0](LICENSE)
