# Docker demo

```bash
docker build -t phaser:demo .
docker run --rm -v "$PWD":/repo:ro phaser:demo --quick    # only the shipped 2D points and the FSK decoder, < 1 min
docker run --rm -v "$PWD":/repo:ro phaser:demo            # all stages, needs the example images, about 12 min
```

| Stage | What runs | Compared with |
| --- | --- | --- |
| 1 | laser pose and mapping from the shipped 2D points | numbers stored in the two notebooks (C1, C2) |
| 2 | stereo calibration from 50 checkerboard pairs | `params/example_stereo_params.pkl` (C3) |
| 3 | laser spot detection in 1239 image pairs | shipped 2D points (C4) |
| 4 | whole calibration from the images only | stored laser pose (C5) |
| 5 | `deploy.py` with replayed images and a recording mirror port | commands that produced the images |
| 6 | FSK decoder of `millimobile/src/main.c` on a **synthetic** signal | paper, Fig. 6a |

The manual approval of each image (`a` key) is replaced by a rule: a frame is approved when the detection lies within
3 pixels of a point that the authors shipped. The limits of C1 to C5 are in `run_demo.py`.
Stage 5 prints the steering error in mm at the depth of the surface. The exit code is 0 only when C1 to C5 pass.

**Expected end of the two runs.** `--quick` runs C1 and C2 and ends with `RESULT: PASS`. The full run ends with
`4/5 checks passed` and `RESULT: FAIL` (exit code 1): C4 finds 93.4 % of the shipped laser points and its limit, written before
the first run, is 95 %. The limit was not changed. 10 of the 65 missing points belong to the first ten spiral images, in which
no laser spot is visible; the other 55 are pose-scan points, for which the nearest detection is 4 to 21 pixels away (median 8).
