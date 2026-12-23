---
venue: IROS
year: 2025
repo: MobileX-CU__Phaser
url: https://github.com/MobileX-CU/Phaser
commit: 07cd60f
paper: "Set Phasers to Stun: Beaming Power and Control to Mobile Robots with Laser Light"
languages: Python, Jupyter notebooks, C (nRF5340 firmware)
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py, docker/hw_standins.py, docker/fsk/fsk_host.c, docker/README_docker.md
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: "bundled (authors' example images, 2D laser points and parameters, 2.6 GB); FSK signal synthetic"
demo: "Laser pose, mirror mapping, stereo calibration, spot detection and deploy.py replayed on the authors' example data, compared with the stored notebook outputs; FSK decoder on a synthetic signal"
run_command: "docker build -t phaser:demo . && docker run --rm -v \"$PWD\":/repo:ro phaser:demo"
result: partial
result_detail: "Calibration software reproduces the authors' stored outputs: laser pose within 0.001 mm, mapping RMS 9.1136/9.2755 equal, stereo parameters equal (0.411 px), pose from the images alone within 1.9 mm. Spot detection gives 93.4 % of the shipped points (limit 95 %, so 4 of 5 checks, demo prints FAIL). deploy.py on replayed scans: median steering error 4.3 mm. The paper's power, speed, BER and robot results need the hardware; no example data for them"
fixes: "headless OpenCV windows; key press per image replaced by a rule; sympy, pandas, pyserial missing in phaser_env.yml; parameter pickle made from __main__; mirrors.csv not in the repository, one line written; cameras and mirror port replaced by replay and recorder"
image_size: 857 MB
build_minutes: 2
work_minutes: 55
date: "2026-12-23"
---

## Summary

Phaser steers a high-power laser onto small robots with a stereo camera pair and a voice-coil mirror, and sends commands by
modulating the laser. All results of the paper (Figs. 5 to 7: irradiance, robot speed, bit error rate, current, robot paths) are
measurements on that hardware, and the paper has no table or number for the accuracy of the calibration. The repository does
contain the calibration and steering software with the authors' example images, points and parameters. That software was run
unmodified on this data and compared with the outputs stored in the notebooks.

It works and repeats the stored numbers. One of five checks written before the first run failed: the spot detector returns
93.4 % of the shipped 2D points, the limit was 95 %. The result is **partial**: none of the paper's experiments can be repeated
without the hardware.

## Repository

- `track_steer/`: calibration and steering (Python), two notebooks with stored outputs, 50 checkerboard pairs, 649 pose-scan
  pairs, 590 spiral-scan pairs (1936 x 1216), the 2D points and the parameters.
- `laser_modulation/`: serial control of the laser power supply. `millimobile/`: robot firmware (nRF5340, Zephyr).
- One branch, no issues, no pull requests, no licence file, no Docker files.

## Steps

1. Read the paper (text and page images) and the code. The repository can give no measured number of the paper. It can be compared
   with the stored notebook outputs, the shipped parameters, and one design figure of the paper, the +-50 deg steering range.
2. **Criteria, written before the first run** (17:06); PASS needs all of C1 to C5:

   | | Check | Limit |
   | --- | --- | --- |
   | C1 | laser pose from the shipped 2D points | plane angle within 0.01 deg, origin within 0.1 mm, basis within 1e-4 of the notebook |
   | C2 | mapping fit from the shipped 2D points | both printed RMS within 0.001 of the notebook |
   | C3 | stereo calibration from the 50 pairs | RMS < 1 px, baseline within 1 %, rotation within 0.5 deg of the shipped file |
   | C4 | spot detection in the images | at least 95 % of the 982 shipped point pairs within 3 px |
   | C5 | whole calibration from the images only | plane angle 90 +- 5 deg, origin within 10 mm of the notebook |

   Comparisons with the paper, reported but not part of PASS: P1 steering range 50 +- 3 deg; P2 median steering error of the
   `deploy.py` chain below 12 mm (radius of the 2.4 cm laser spot); P3 FSK decoder without errors from 16 mV (3 dB) on.
3. Image with the versions of `phaser_env.yml` (that file has macOS build strings, so it cannot be used directly on Linux).
   `sympy`, `pandas` and `pyserial` are imported but not listed there.
4. The notebooks open a window per image and wait for the key `a`. The demo calls the same functions in the same order and answers
   the prompt itself: a frame is approved when the detection lies within 3 px of a point the authors shipped.
5. **Run 1: C2 and C4 failed.** C2 was a mistake of the demo: it passed the laser pose of C1 to the mapping, while `mapping.ipynb`
   reads `params/example_laser_params.pkl`, which holds a *different* pose (origin 72.7 mm and axes 1.79 deg away). With the
   notebook's input, both RMS values agree with the stored ones. The limit was not changed. C4 was left as it is.
6. `deploy.py` was run unmodified with replayed images as the two cameras, and with the authors' `lib/mirror.py` writing to a serial
   port that records the commands. The steering error is the difference between the command that `deploy.py` sends for the laser
   spot it sees and the command that produced this spot, converted to mm at the depth of the surface.
7. Runs 2 and 3 with the final demo; numbers below. The firmware was not built (it needs the Nordic SDK); only `update_comms()` of
   `main.c` was compiled for the host.

## Result

```
== 1. Laser pose and mapping from the shipped 2D points (notebook steps)
[demo] C1 laser pose PASS: angle between tangent planes 90.7723 deg (stored 90.7723); origin [129.992  -4.667  -8.636] mm, 0.0009 mm from the stored one; largest difference in the basis 3.7e-07
  shipped example_laser_params.pkl: origin [121.22  -6.67  63.56] mm, 72.7 mm and 1.79 deg from the pose of C1
[demo] C2 mapping fit PASS: printed Mirror RMS 9.1136 / 9.2755 (stored 9.1136 / 9.2755)
  [shipped pose] residual of the fit: RMS 0.00161 / 0.00155 in command units (commands within +-0.28); on the surface at 1302 mm: median 3.01 mm, 95 % 5.62 mm, max 9.3 mm (n=590)
  [shipped pose] P1 steering range (paper +-50 deg), extrapolated to command 1: x 52.4 deg, y 45.3 deg; ratio of the slopes y/x 0.779; measured angles theta -18.9..19.8, phi -15.4..15.8 deg
  same with the pose of C1: printed Mirror RMS 8.6486 / 8.8070
  [pose of C1] residual of the fit: RMS 0.00146 / 0.00150 in command units (commands within +-0.28); on the surface at 1373 mm: median 2.75 mm, 95 % 5.36 mm, max 8.2 mm (n=590)
  [pose of C1] P1 steering range (paper +-50 deg), extrapolated to command 1: x 50.9 deg, y 43.8 deg; ratio of the slopes y/x 0.778; measured angles theta -19.0..17.8, phi -14.6..14.9 deg
  note: geometry.py:197 computes the RMS of (phi - fit), not (command - fit)

== 2. Stereo calibration from the 50 image pairs
[demo] C3 stereo calibration PASS: reprojection RMS 0.411 px (single cameras 0.203, 0.227); baseline 241.90 mm (shipped 241.91); rotation 0.000 deg from the shipped one
  focal length left 1158.6 px (shipped 1158.6), right 1079.1 px (shipped 1079.1)

== 3. Laser spot detection from the images (shipped camera parameters)
  target angle of the authors: command x=0.86 (matches per command: {'0.86': [0, 1, 2], '0.88': [0], '0.98': [0], '0.76': [1], '0.62': [2], '0.72': [2], '0.84': [2]})
[demo] C4 spot detection FAIL: 337/392 pose and 580/590 mapping pairs within 3 px in both cameras (93.4 %); mapping pairs identical to the pixel: 580; 238 s
  mapping frames that differ: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] (our left pixel [1829, 59]...)

== 4. Whole calibration from the images only (own cameras, own detections)
[demo] C5 images only PASS: angle between tangent planes 90.77 deg; origin [131.46  -3.86  -9.53] mm, 1.90 mm from the stored one; axes 0.172 deg from the stored ones
  mapping: printed RMS 8.712 / 8.872; fit residual median 2.77 mm, 95 % 5.32 mm at 1374 mm
  without any approval (all frames): angle 90.99 deg, origin [127.7   20.3  317.31] mm

== 5. deploy.py (unmodified), replayed images as cameras, recording mirror port [shipped pose]
  928 image pairs replayed, 928 mirror commands sent; first: ['xy= 0.6458;0.3702', 'xy= 0.6457;0.3717']
  range scale of the pose scans relative to the mapping scan, estimated: 0.293
  mapping  n=590 depth  1297 mm: steering error median  3.21 mm, 95 %  6.53 mm, below 12 mm: 98 %
  plane_0  n= 65 depth   858 mm: steering error median  5.64 mm, 95 % 13.01 mm, below 12 mm: 94 %
  plane_1  n=122 depth   677 mm: steering error median  3.29 mm, 95 %  6.61 mm, below 12 mm: 100 %
  plane_2  n= 70 depth   542 mm: steering error median  3.35 mm, 95 % 11.53 mm, below 12 mm: 94 %
  plane_3  n= 72 depth  1215 mm: steering error median 14.56 mm, 95 % 116.88 mm, below 12 mm: 18 %
  P2 steering error on scans not used for the mapping (n=329): median 4.27 mm, 95 % 21.78 mm; expectation median < 12 mm: met
  computing time per frame without camera and mirror: 19.4 ms (indicative; {'capture': 81.88998133971772, 'trim': 0.010805140281545705, 'undistort': 0.13870925738893705, 'blob detection': 16.305979212810254, 'triangulate': 0.5147793683512457, 'transform': 0.2830997109413147, 'mapping': 0.026644560797461147, 'steering': 1.2310435032022409, 'downsampling': 2.110307843520723})

== 5. deploy.py (unmodified), replayed images as cameras, recording mirror port [pose of C1]
  928 image pairs replayed, 928 mirror commands sent; first: ['xy= 0.5156;0.2943', 'xy= 0.5152;0.2955']
  range scale of the pose scans relative to the mapping scan, estimated: 0.283
  mapping  n=590 depth  1368 mm: steering error median  2.94 mm, 95 %  6.30 mm, below 12 mm: 98 %
  plane_0  n= 67 depth   933 mm: steering error median  8.06 mm, 95 % 12.81 mm, below 12 mm: 91 %
  plane_1  n=125 depth   749 mm: steering error median  8.33 mm, 95 % 11.99 mm, below 12 mm: 94 %
  plane_2  n= 73 depth   615 mm: steering error median  7.18 mm, 95 % 16.46 mm, below 12 mm: 79 %
  plane_3  n= 72 depth  1287 mm: steering error median 13.50 mm, 95 % 116.72 mm, below 12 mm: 32 %
  P2 steering error on scans not used for the mapping (n=337): median 8.88 mm, 95 % 19.40 mm; expectation median < 12 mm: met
  computing time per frame without camera and mirror: 19.0 ms (indicative; {'capture': 82.54841920630686, 'trim': 0.009898738614444074, 'undistort': 0.10310473113224425, 'blob detection': 16.187305594312733, 'triangulate': 0.37671599922509025, 'transform': 0.18721716157321272, 'mapping': 0.02583630126098107, 'steering': 1.2196798262924984, 'downsampling': 2.085303181204303})

== 6. FSK decoder of the robot firmware on a SYNTHETIC signal (host build of update_comms)
  main.c as released (P2P_MAX 40), mV as computed by the firmware: wrong decisions in % (12.5 Hz left | 25 Hz right | 0 Hz forward)
      8 mV (SNR   0.0 dB):  19.96 |   8.49 |  16.70
     12 mV (SNR   1.8 dB):   2.70 |   1.03 |  16.70
     16 mV (SNR   3.0 dB):   0.18 |   0.03 |  16.70
     20 mV (SNR   4.0 dB):   0.00 |   0.00 |  16.70
     30 mV (SNR   5.7 dB):  16.25 |  12.55 |  16.70
     45 mV (SNR   7.5 dB): 100.00 | 100.00 |  16.70
     55 mV (SNR   8.4 dB): 100.00 | 100.00 |  16.70
  P2P_MAX 120 ('ORIG: 120'), mV as computed by the firmware: wrong decisions in % (12.5 Hz left | 25 Hz right | 0 Hz forward)
      8 mV (SNR   0.0 dB):  19.96 |   8.49 |  16.70
     12 mV (SNR   1.8 dB):   2.70 |   1.03 |  16.70
     16 mV (SNR   3.0 dB):   0.18 |   0.03 |  16.70
     20 mV (SNR   4.0 dB):   0.00 |   0.00 |  16.70
     30 mV (SNR   5.7 dB):   0.00 |   0.00 |  16.70
     45 mV (SNR   7.5 dB):   0.00 |   0.00 |  16.70
     55 mV (SNR   8.4 dB):   0.00 |   0.00 |  16.70
  main.c as released (P2P_MAX 40), mV = voltage at the ADC input: wrong decisions in % (12.5 Hz left | 25 Hz right | 0 Hz forward)
      8 mV (SNR   0.0 dB):  95.87 |  93.16 |   0.00
     12 mV (SNR   1.8 dB):  34.71 |  30.08 |   0.00
     16 mV (SNR   3.0 dB):   0.53 |   0.33 |   0.00
     20 mV (SNR   4.0 dB):   0.00 |   0.00 |   0.00
     30 mV (SNR   5.7 dB):   0.00 |   0.00 |   0.00
     45 mV (SNR   7.5 dB):   0.00 |   0.00 |   0.00
     55 mV (SNR   8.4 dB):   0.00 |   0.00 |   0.00

[demo] 4/5 checks passed; outputs in /out
[demo] note: only C4 failed; this is the known result (93.4 % found, limit 95 %), see docker/README_docker.md
[demo] RESULT: FAIL
```

Output of run 2; stage 6 and the note at the end are from the run of the corrected demo on the pull-request branch (see "Corrections"), which gave the same numbers in stages 1 to 5. Run 3 gave the same numbers; only the times differ. Each run took about 12 minutes. In run 1 (demo with the wrong input for C2) C1, C3, C4 and C5 had the same values, C2 printed 8.6486 / 8.8070, and P2 was 16.0 mm
(not met) because of the same mistake: the mapping came from one laser pose and `deploy.py` used the other.

Comparison (R = output stored in the authors' notebook or parameter file, P = paper):

| Quantity | Reference | Ours |
| --- | --- | --- |
| Angle between tangent planes | 90.7723 deg (R) | 90.7723 deg; from images only 90.77 deg |
| Laser origin in the camera frame | [129.99, -4.67, -8.63] mm (R) | 0.0009 mm away; from images only 1.90 mm away |
| Mapping "Mirror x / y RMS" | 9.1136 / 9.2755 (R) | 9.1136 / 9.2755 |
| Stereo baseline, focal lengths | 241.91 mm; 1158.6, 1079.1 px (R) | 241.90 mm; 1158.6, 1079.1 px |
| Stereo reprojection error | "well below 1" px (README) | 0.411 px |
| Laser points found in the images | 982 (R) | 917 within 3 px (580 of 590 mapping, 337 of 392 pose) |
| Steering range | +-50 deg (P, Sec. III-A) | x 52.4, y 45.3 deg, extrapolated from +-20 deg of data |
| Steering error | no number; "even 1 cm" is critical (P, Sec. III-A) | median 4.27 mm, 95 % 21.8 mm on scans not used for the mapping |
| Irradiance, speed, range, current, BER, robot paths | Figs. 5 to 7 (P) | not possible without the hardware |

- **C4.** The first 10 spiral images (`0_...png` to `9_...png`) show no laser spot, although the shipped points have one for each;
  the other 580 agree to the pixel. In the pose scans, 55 shipped points have no detection within 3 px; for all of them the
  nearest one is 4 to 21 px away (median 8 px). Another threshold does not help (plane 2, x axis: 36 of 38 points with the
  authors' offset of 10, at most 13 with offsets 0, 5, 15 and 20). The ten images
  come from another recording: the background differs from image 10 on, the grey values at the shipped points are 1 to 6, and no shift
  of -10 to +10 between images and points gives a match. A later recording with the laser off may have overwritten them (not confirmed).
- **P1.** Met for x (52.4 deg), not for y (45.3 deg). The y/x ratio of the slopes is 0.779, and the paper gives 39 deg between the
  fixed mirror and the axis of the steerable mirror: cos 39 deg = 0.777. A mirror hit at an angle turns the beam less about one axis,
  so this difference is probably the geometry of the design and not an error.
- **P2.** Met: median 4.27 mm with the shipped pose, 8.88 mm with the pose of C1. Two limits: the scale between the commands of the
  pose scans and of the spiral scan is not recorded, so one number was estimated from the same data (0.293), which favours the result;
  and planes 1 to 3 were used for the pose of C1 (not for the mapping). Plane 3 is much worse (median 14.6 mm, 95 % 117 mm); some
  of its spots are not on the scan line. On the spiral itself the median is 3.2 mm. The target here is the recorded laser spot, not a
  retroreflector, and nothing moves.
- **P3 (synthetic signal, corrected).** Square wave plus Gaussian noise whose peak-to-peak range is about the paper's 8 mV. The firmware's mV are
  half of the voltage at the ADC input (next section), and the paper does not say which of the two it reports, so both were run. At 16 mV
  (3 dB) 0.03 to 0.53 % of the left and right decisions are wrong (paper: none above 3 dB), and none from 20 mV on, unless signal plus noise
  reach `P2P_MAX`. A constant beam (forward) is read as a turn in 16.7 % of the steps if the mV are those of the firmware, because noise
  sometimes passes the 8 mV gate, and never if they are the input voltage. This depends on the noise model.

Observations in the code:

- `millimobile/src/main.c:224` has `P2P_MAX 40` with the comment `ORIG: 120` (`main_comms.c`, which is not built, has 120). Signals of 40 mV or
  more are rejected, and the robot drives forward. The paper reports 40 to 55 mV in the robot experiments (Sec. IV-C), where the signal
  strength is the peak-to-peak range at the ADC. This is **not** necessarily a contradiction: `readADC()` converts the differential 12 bit
  reading with `adc_raw_to_millivolts(..., resolution 12)`, while Zephyr's `adc_raw_to_millivolts_dt()` uses one bit less for differential
  channels, so the firmware's values are half of the input voltage. If the paper reports the voltage, 40 to 55 mV are 20 to 27 in the
  firmware and the synthetic test has no errors; if it reports the firmware's values, all left and right commands are lost with 40 and
  none with 120. A question for the authors.
- `geometry.py:197` computes the RMS as `y - fit`, but the function fits `z`. The printed "Mirror RMS" of 9.1 is therefore mostly the
  spread of the angle phi in degrees. The real residual is 0.0016 in command units, about 3 mm on the surface, so the fit is
  much better than the printed number suggests. The fit itself is not affected.
- `params/example_laser_params.pkl` is not the pose that `laser_pose_recovery.ipynb` prints and saves (see step 5). None of the 11 choices of
  at least two planes gives it (closest: without plane 3, axes 0.51 deg and origin 26 mm away), nor do the other stereo parameter files in
  `params/` that could be used. It is the pose behind the stored output of `mapping.ipynb`.
- `laser_calibration.py:91-93` takes the target angle from an unsorted `glob`, so the beam used for the laser origin depends on the
  file system. The authors' points correspond to the command x = 0.86, which the demo selects; the file system here gives 0.18. With our
  detections, the z of the origin is -14 mm for 0.86, between -14 and -63 mm for the commands from 0.62 to 0.98, and -128 mm for 0.18. The
  mapping absorbs most of such an error: the two poses 73 mm apart leave similar fit residuals (median 3.0 and 2.8 mm).
- `visualize_poses()` (`laser_calibration.py:690`) changes the sign of the first two elements of the caller's `T`, because `reshape` returns a
  view. Harmless in the notebook, where it is the last step.
- `deploy.py` needs `mirrors.csv` and `params/example_mir_*_popt.npy`; they are not in the repository. The second pair can be made with
  `mapping.ipynb`. The folder `experiments`, named in the README, is missing too.
- Without any approval of the frames, the pose is wrong in z (origin at 317 mm instead of -9 mm), so the manual step matters.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/MobileX-CU__Phaser.git
cd MobileX-CU__Phaser
docker build -t phaser:demo .
docker run --rm -v "$PWD":/repo:ro phaser:demo --quick    # without the images, below 1 min
docker run --rm -v "$PWD":/repo:ro phaser:demo            # all stages, about 12 min on 2 CPUs
```

The clone is about 4.4 GB. To keep the outputs, add `-v <out>:/out -e PHASER_OUT=/out --user "$(id -u):$(id -g)"`. The full demo ends
with `RESULT: FAIL` (exit code 1) because of C4; `--quick` runs only C1 and C2 and ends with PASS.

The branch `osrr-replication` holds the demo before the correction of stage 6; stages 1 to 5 are the same.

## Corrections (2026-12-23, while preparing the pull request)

- **Stage 6 (FSK decoder).** The first version of `fsk_host.c` gave the decoder the voltage at the ADC input, while the firmware computes half of
  it. The first log said that with `P2P_MAX 40` all left and right commands are lost at the paper's 45 and 55 mV; this holds only if the paper
  reports the firmware's values. The test now covers both readings. Stage 6 is not part of PASS, so the result does not change.
- **First ten spiral images, laser pose file, target angle:** checked with separate tests; texts above extended.
- The demo prints a note when only C4 fails. No criterion was changed.

## Limitations / notes

- No camera, laser, mirror or robot was used. Tracking of a moving retroreflector, power delivery and communication were not tested.
- Approving frames by comparison with the shipped points makes C5 depend on them for the choice of frames, not for the pixel values.
- The software part of `deploy.py` took 19 to 24 ms per frame on 2 shared CPU cores, mostly blob detection on the speckled spot. Indicative only.
- Containers ran with 2 CPUs and without GPU. No compilation jobs apart from one small C file.
- The raw output of all runs and tests is kept by us.

## Reviewer note (2026-12-23)

- The reference values of C1 and C2 were read again from the stored outputs of the two notebooks: 90.7723 deg, origin [129.9924, -4.6667, -8.6347] mm, RMS 9.1136 and 9.2755. The demo gives the same.
- Checked in the source: `geometry.py` fits `z` and computes the RMS with `y - fit`; `main.c` has `P2P_MAX 40` with the comment `ORIG: 120`.
- The criterion file is dated 17:06, before the first run. After run 1 only the input of C2 was corrected (the pose file that the notebook reads); the limits were not changed.
- C1 to C3 and C5 compare with outputs of the authors, not with the paper. The steering error needs one scale factor estimated from the same data, so it is an indication only.
- **Why partial:** the calibration software is reproduced, but no measured number of the paper can be checked without the hardware, and check C4 failed (93.4 %, limit 95 %).
