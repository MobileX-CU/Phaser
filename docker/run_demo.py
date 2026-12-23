"""Headless replication demo of Phaser's calibration and steering software on the authors' example data.

Runs the authors' unmodified functions (track_steer/) and compares with the numbers stored in their notebooks, the
shipped parameter files and the paper. See docker/README_docker.md for the stages and the pass criteria."""
import argparse
import contextlib
import glob
import json
import os
import pickle
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import matplotlib
import numpy as np

import hw_standins

matplotlib.use("Agg")

REPO = os.environ.get("PHASER_REPO", "/repo")
OUT = os.environ.get("PHASER_OUT") or tempfile.mkdtemp(prefix="phaser_out_")
TS = os.path.join(REPO, "track_steer")
POSE_IMG = os.path.join(TS, "pose_recovery_input/example/images")
POSE_NPY = os.path.join(TS, "pose_recovery_input/example/npys")
MAP_IMG = os.path.join(TS, "mapping_input/example/images")
MAP_NPY = os.path.join(TS, "mapping_input/example/npys")
CAL_IMG = os.path.join(TS, "stereo_calibration_input/example/images")

# Printed in the authors' notebooks (stored outputs of laser_pose_recovery.ipynb and mapping.ipynb)
REF_ANGLE = 90.77227589897902
REF_T = np.array([129.99242157, -4.66668876, -8.63474013])
REF_B = np.array([[0.96562307, 0.0033754, -0.2599244], [-0.01057962, 0.99959752, -0.0263226],
                  [0.25973094, 0.02816761, 0.96527013]])
REF_RMS = (9.113597951542644, 9.275488046500769)
SPOT_RADIUS_MM = 12.0  # paper, Sec. III-A: spot 2.4 cm in diameter at 1.3 m

checks = {}
results = {}


def say(text=""):
    print(text, flush=True)


def check(name, ok, text):
    checks[name] = bool(ok)
    say(f"[demo] {name} {'PASS' if ok else 'FAIL'}: {text}")


@contextlib.contextmanager
def quiet(name):
    """Send the authors' console output to a file in OUT."""
    with open(os.path.join(OUT, name), "w") as log, contextlib.redirect_stdout(log):
        yield


def read_log(name):
    with open(os.path.join(OUT, name)) as f:
        return f.read()


def steer_of(path):
    x, y = re.search(r"_x(-?[\d.e-]+)_y(-?[\d.e-]+)\.png$", path).groups()
    return float(x), float(y)


def frame_no(path):
    return int(os.path.basename(path).split("_")[0])


def rot_deg(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def angles(p):
    return np.degrees(np.arctan2(p[:, 0], p[:, 2])), np.degrees(np.arctan2(p[:, 1], p[:, 2]))


# ---------------------------------------------------------------- authors' code
def setup_authors():
    """Work on a copy of the code (the repository stays read-only); replace the OpenCV windows."""
    work = tempfile.mkdtemp(prefix="phaser_work_")
    for f in glob.glob(os.path.join(TS, "*.py")):
        shutil.copy(f, work)
    shutil.copytree(os.path.join(TS, "lib"), os.path.join(work, "lib"))
    shutil.copytree(os.path.join(TS, "params"), os.path.join(work, "params"))
    os.chdir(work)
    sys.path.insert(0, work)
    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = lambda *a, **k: -1
    cv2.destroyAllWindows = lambda *a, **k: None
    import laser_calibration
    import stereo_calibration
    # example_stereo_params.pkl was pickled from __main__, as in the notebooks (from stereo_calibration import *)
    for cls in ("StereoCameraParams", "SingleCameraParameters", "CamType"):
        setattr(sys.modules["__main__"], cls, getattr(stereo_calibration, cls))
    return work, laser_calibration, stereo_calibration


def load(path):
    with open(path, "rb") as f:  # the authors' own parameter files
        return pickle.load(f)


def pose(lc, stereo, points, log):
    """Steps 2 to 4 of laser_pose_recovery.ipynb."""
    with quiet(log):
        x3, y3, t3 = lc.get_laser_pose_recovery_points3d(stereo, 4, input_folder_path=points, skip_planes=[0])
        basis, line = lc.recover_laser_basis(x3, y3)
        trans = lc.recover_laser_translation(basis, line, t3, x3, y3, target_angle_axis="x")
    lc.plt.close("all")
    angle = float(re.search(r"tangent planes.*: ([\d.]+)", read_log(log)).group(1))
    return lc.LaserPoseParams(basis, trans), angle


def mapping(lc, stereo, laser, points, out, log):
    """get_mapping_functions of mapping.ipynb, plus the residual in the units of the mirror command."""
    os.makedirs(out, exist_ok=True)
    with quiet(log):
        lc.get_mapping_functions(stereo, laser, input_folder_path=points, output_folder_path=out)
    lc.plt.close("all")
    rms = [float(v) for v in re.findall(r"Mirror [xy] RMS: ([\d.]+)", read_log(log))]
    popt = np.load(f"{out}/mir_x_popt.npy"), np.load(f"{out}/mir_y_popt.npy")
    p3 = np.load(f"{out}/mapping_p3ds.npy")
    steers = np.load(f"{points}/mapping_steers.npy")
    data = np.vstack(angles(p3))
    residual = np.vstack([lc.func_degree2(data, *popt[i]) - steers[:, i] for i in range(2)]).T
    return popt, rms, p3, steers, residual


def error_mm(p3, dcmd, popt):
    """Displacement of the beam on a surface at the depth of p3 for a command error dcmd (inverse Jacobian of the map)."""
    th, ph = angles(p3)
    out = np.zeros(len(p3))
    for i in range(len(p3)):
        jac = np.array([[c[1] + 2 * c[3] * th[i] + c[4] * ph[i], c[2] + c[4] * th[i] + 2 * c[5] * ph[i]] for c in popt])
        da = np.radians(np.linalg.solve(jac, dcmd[i]))
        z = p3[i, 2]
        out[i] = np.hypot(z / np.cos(np.radians(th[i])) ** 2 * da[0], z / np.cos(np.radians(ph[i])) ** 2 * da[1])
    return out


# ---------------------------------------------------------------- detection with a substitute for the manual approval
class Approver:
    """Records the detections of the authors' blob detector and answers the 'press a to approve' prompt."""

    def __init__(self, lc, rule):
        self.lc, self.rule, self.found, self.log = lc, rule, [], []
        self.original = lc.get_brightest_contour

    def __enter__(self):
        def spy(*args, **kwargs):
            blob = self.original(*args, **kwargs)
            self.found.append(None if blob is None else blob["center"])
            return blob

        def key(_delay=0):
            if len(self.found) < 2:
                return -1
            left, right = self.found[-2:]
            self.found.clear()
            ok = left is not None and right is not None and self.rule(len(self.log), left, right)
            self.log.append((left, right, ok))
            return ord("a") if ok else ord("n")

        self.lc.get_brightest_contour = spy
        self.lc.cv2.waitKey = key
        return self

    def __exit__(self, *exc):
        self.lc.get_brightest_contour = self.original
        self.lc.cv2.waitKey = lambda *a, **k: -1
        return False


def pose_frames():
    """Frames in the order in which get_laser_pose_recovery_points2d reads them."""
    frames = []
    for plane in range(4):
        for axis in "xy":
            for f in sorted(glob.glob(f"{POSE_IMG}/plane_{plane}/{axis}/LEFT/*.png"), key=frame_no):
                frames.append((plane, axis, f))
    return frames


def run_pose_detection(lc, params_path, rule, out, target):
    """Step 1 of the notebook. The authors take entry len/3 of an UNSORTED glob as target angle, so the result depends
    on the file system; here glob is ordered so that this entry is `target`."""
    plain = glob.glob

    def ordered(pattern):
        files = sorted(plain(pattern), key=frame_no)
        if pattern.endswith("plane_0/x/LEFT/*.png"):
            pick = [f for f in files if f"_x{target}_" in f]
            files = [f for f in files if f not in pick]
            files[(len(files) + 1) // 3:(len(files) + 1) // 3] = pick
        return files

    lc.glob.glob = ordered
    try:
        with Approver(lc, rule) as approver, quiet(os.path.basename(out) + ".log"):
            lc.get_laser_pose_recovery_points2d(POSE_IMG, params_path, 4, manual_approve=True, output_folder_path=out)
    finally:
        lc.glob.glob = plain
    return approver.log


def run_mapping_detection(lc, stereo, out, rule=lambda i, a, b: True):
    with Approver(lc, rule) as approver, quiet(os.path.basename(out) + ".log"):
        lc.get_mapping_points2d(MAP_IMG, stereo, manual_approve=True, output_folder_path=out)
    return approver.log


# ---------------------------------------------------------------- stages
def stage_shipped_points(lc):
    say("\n== 1. Laser pose and mapping from the shipped 2D points (notebook steps)")
    stereo = load("params/example_stereo_params.pkl")
    laser, angle = pose(lc, stereo, POSE_NPY, "pose_shipped_points.log")
    dt = float(np.linalg.norm(laser.pose_T - REF_T))
    db = float(np.abs(laser.pose_R - REF_B).max())
    check("C1 laser pose", abs(angle - REF_ANGLE) < 0.01 and dt < 0.1 and db < 1e-4,
          f"angle between tangent planes {angle:.4f} deg (stored {REF_ANGLE:.4f}); origin {np.round(laser.pose_T, 3)} mm, "
          f"{dt:.4f} mm from the stored one; largest difference in the basis {db:.1e}")
    # mapping.ipynb reads the laser pose from params/example_laser_params.pkl, which is NOT the pose of C1
    shipped = load("params/example_laser_params.pkl")
    say(f"  shipped example_laser_params.pkl: origin {np.round(shipped.pose_T, 2)} mm, "
        f"{np.linalg.norm(shipped.pose_T - REF_T):.1f} mm and {rot_deg(shipped.pose_R, REF_B):.2f} deg from the pose of C1")
    popt, rms, p3, steers, res = mapping(lc, stereo, shipped, MAP_NPY, os.path.join(OUT, "map_shipped"), "map_shipped.log")
    check("C2 mapping fit", all(abs(a - b) < 1e-3 for a, b in zip(rms, REF_RMS)),
          f"printed Mirror RMS {rms[0]:.4f} / {rms[1]:.4f} (stored {REF_RMS[0]:.4f} / {REF_RMS[1]:.4f})")
    report_fit("shipped pose", popt, p3, steers, res)
    second = mapping(lc, stereo, laser, MAP_NPY, os.path.join(OUT, "map_c1_pose"), "map_c1_pose.log")
    say(f"  same with the pose of C1: printed Mirror RMS {second[1][0]:.4f} / {second[1][1]:.4f}")
    report_fit("pose of C1", second[0], *second[2:])
    say("  note: geometry.py:197 computes the RMS of (phi - fit), not (command - fit)")
    results.update(angle=angle, origin=laser.pose_T.tolist(), printed_rms=rms)
    return stereo, {"shipped pose": (shipped, popt), "pose of C1": (laser, second[0])}


def report_fit(name, popt, p3, steers, res):
    """Fit residual in command units and in mm, and the steering range that the map implies."""
    th, ph = angles(p3)
    true_rms = np.sqrt((res ** 2).mean(0))
    mm = error_mm(p3, res, popt)
    say(f"  [{name}] residual of the fit: RMS {true_rms[0]:.5f} / {true_rms[1]:.5f} in command units (commands within "
        f"+-{np.abs(steers).max():.2f}); on the surface at {p3[:, 2].mean():.0f} mm: median {np.median(mm):.2f} mm, "
        f"95 % {np.percentile(mm, 95):.2f} mm, max {mm.max():.1f} mm (n={len(mm)})")
    # steering range: Optotune normalised coordinate = tan(optical angle) / tan(50 deg) at full scale
    tanx = np.polyfit(steers[:, 0], np.tan(np.radians(th)), 1)[0]
    tany = np.polyfit(steers[:, 1], np.tan(np.radians(ph)), 1)[0]
    rng = np.degrees(np.arctan(np.abs([tanx, tany])))
    say(f"  [{name}] P1 steering range (paper +-50 deg), extrapolated to command 1: x {rng[0]:.1f} deg, y {rng[1]:.1f} deg; "
        f"ratio of the slopes y/x {abs(tany / tanx):.3f}; measured angles theta {th.min():.1f}..{th.max():.1f}, "
        f"phi {ph.min():.1f}..{ph.max():.1f} deg")
    results[f"fit {name}"] = dict(rms_command=true_rms.tolist(), mm_median=float(np.median(mm)),
                                  mm_p95=float(np.percentile(mm, 95)), range_deg=rng.tolist())


def stage_stereo(sc, ref):
    say("\n== 2. Stereo calibration from the 50 image pairs")
    with quiet("stereo_calibration.log"):
        own = sc.StereoCameraCalibrator(f"{CAL_IMG}/LEFT", f"{CAL_IMG}/RIGHT", square_size=29).calibrate()
    log = read_log("stereo_calibration.log")
    rms = float(re.search(r"Reprojection error \(pixels\): ([\d.]+)", log).group(1))
    mono = [float(v) for v in re.findall(r"Intrinsic Calibration RMS: ([\d.]+)", log)]
    base, base_ref = np.linalg.norm(own.T), np.linalg.norm(ref.T)
    rot = rot_deg(own.R, ref.R)
    check("C3 stereo calibration", rms < 1 and abs(base / base_ref - 1) < 0.01 and rot < 0.5,
          f"reprojection RMS {rms:.3f} px (single cameras {mono[0]:.3f}, {mono[1]:.3f}); baseline {base:.2f} mm "
          f"(shipped {base_ref:.2f}); rotation {rot:.3f} deg from the shipped one")
    say(f"  focal length left {own.cam1_params.K[0, 0]:.1f} px (shipped {ref.cam1_params.K[0, 0]:.1f}), "
        f"right {own.cam2_params.K[0, 0]:.1f} px (shipped {ref.cam2_params.K[0, 0]:.1f})")
    with open("params/own_stereo_params.pkl", "wb") as f:
        pickle.dump(own, f)
    results.update(stereo_rms=rms, mono_rms=mono, baseline=float(base), baseline_shipped=float(base_ref), stereo_rot=rot)
    return load("params/own_stereo_params.pkl")


def stage_detection(lc, stereo):
    say("\n== 3. Laser spot detection from the images (shipped camera parameters)")
    frames = pose_frames()
    ref = {(p, a): np.hstack([np.load(f"{POSE_NPY}/plane_{p}_{a}_uvs{s}.npy") for s in (1, 2)])
           for p in range(4) for a in "xy"}
    hit = {k: np.zeros(len(v), bool) for k, v in ref.items()}

    def rule(i, left, right):
        plane, axis, _ = frames[i]
        near = np.abs(ref[plane, axis] - np.array(left + right)).max(1) <= 3
        hit[plane, axis] |= near
        return near.any()

    target_ref = np.load(f"{POSE_NPY}/target_angle_uvs1.npy")
    start = time.time()
    out = os.path.join(OUT, "points_shipped_cam")
    log = run_pose_detection(lc, "params/example_stereo_params.pkl", rule, out, "0.18")
    # which command did the authors use as target angle? (their 2D points tell)
    votes = {}
    for (plane, axis, f), (left, _, _) in zip(frames, log):
        if axis == "x" and left is not None and (np.abs(target_ref - np.array(left)).max(1) <= 3).any():
            votes.setdefault(os.path.basename(f).split("_x")[1].split("_")[0], []).append(plane)
    target = max(votes, key=lambda k: len(votes[k]))
    say(f"  target angle of the authors: command x={target} (matches per command: {votes})")
    maps = os.path.join(OUT, "map_points_shipped_cam")
    run_mapping_detection(lc, stereo, maps)
    ours = np.hstack([np.load(f"{maps}/mapping_uvs{s}.npy") for s in (1, 2)])
    theirs = np.hstack([np.load(f"{MAP_NPY}/mapping_uvs{s}.npy") for s in (1, 2)])
    same = len(ours) == len(theirs)
    ok_map = int((np.abs(ours - theirs).max(1) <= 3).sum()) if same else 0
    n_pose, ok_pose = sum(map(len, ref.values())), int(sum(h.sum() for h in hit.values()))
    share = (ok_pose + ok_map) / (n_pose + len(theirs))
    exact = int((ours == theirs).all(1).sum()) if same else 0
    check("C4 spot detection", share >= 0.95,
          f"{ok_pose}/{n_pose} pose and {ok_map}/{len(theirs)} mapping pairs within 3 px in both cameras "
          f"({100 * share:.1f} %); mapping pairs identical to the pixel: {exact}; {time.time() - start:.0f} s")
    results.update(det_pose=[ok_pose, n_pose], det_map=[ok_map, len(theirs)], det_exact=exact, target=target)
    approved = [entry[2] for entry in log]
    near = (np.abs(ours - theirs).max(1) <= 3) if same else np.ones(len(ours), bool)
    if not near.all():
        say(f"  mapping frames that differ: {np.where(~near)[0].tolist()} (our left pixel {ours[~near][0, :2].tolist()}...)")
    return approved, near, target


def stage_images_only(lc, own, approved, near, target):
    say("\n== 4. Whole calibration from the images only (own cameras, own detections)")
    out = os.path.join(OUT, "points_own_cam")
    log = run_pose_detection(lc, "params/own_stereo_params.pkl", lambda i, a, b: approved[i], out, target)
    laser, angle = pose(lc, own, out, "pose_own.log")
    dt = float(np.linalg.norm(laser.pose_T - REF_T))
    rot = rot_deg(laser.pose_R, REF_B)
    check("C5 images only", abs(angle - 90) < 5 and dt < 10,
          f"angle between tangent planes {angle:.2f} deg; origin {np.round(laser.pose_T, 2)} mm, {dt:.2f} mm from the "
          f"stored one; axes {rot:.3f} deg from the stored ones")
    maps = os.path.join(OUT, "map_points_own_cam")
    run_mapping_detection(lc, own, maps, lambda i, a, b: near[i])  # same approval rule as for the pose
    popt, rms, p3, _, res = mapping(lc, own, laser, maps, os.path.join(OUT, "map_own"), "map_own.log")
    mm = error_mm(p3, res, popt)
    say(f"  mapping: printed RMS {rms[0]:.3f} / {rms[1]:.3f}; fit residual median {np.median(mm):.2f} mm, "
        f"95 % {np.percentile(mm, 95):.2f} mm at {p3[:, 2].mean():.0f} mm")
    # fully automatic: every frame with a blob in both images is taken (manual_approve=False of the authors)
    auto = os.path.join(OUT, "points_auto")
    os.makedirs(auto, exist_ok=True)
    frames, sets, tgt = pose_frames(), {}, []
    for (plane, axis, f), (left, right, _) in zip(frames, log):
        if left is None or right is None:
            continue
        sets.setdefault((plane, axis), []).append(left + right)
        if axis == "x" and f"_x{target}_" in f:
            tgt.append(left + right)
    for (plane, axis), uv in sets.items():
        for s in (1, 2):
            np.save(f"{auto}/plane_{plane}_{axis}_uvs{s}.npy", np.array(uv)[:, 2 * s - 2:2 * s])
    for s in (1, 2):
        np.save(f"{auto}/target_angle_uvs{s}.npy", np.array(tgt)[:, 2 * s - 2:2 * s])
    try:
        laser_auto, angle_auto = pose(lc, own, auto, "pose_auto.log")
        say(f"  without any approval (all frames): angle {angle_auto:.2f} deg, origin {np.round(laser_auto.pose_T, 2)} mm")
        results.update(auto_angle=angle_auto, auto_origin=laser_auto.pose_T.tolist())
    except (ValueError, np.linalg.LinAlgError) as err:
        say(f"  without any approval (all frames): the pose recovery stops ({err})")
    results.update(own_angle=angle, own_origin=laser.pose_T.tolist(), own_fit_mm=float(np.median(mm)))


def stage_deploy(work, name, laser, popt, approved):
    say(f"\n== 5. deploy.py (unmodified), replayed images as cameras, recording mirror port [{name}]")
    tag = name.replace(" ", "_")
    with open("params/example_laser_params.pkl", "wb") as f:
        pickle.dump(laser, f)
    np.save("params/example_mir_x_popt.npy", popt[0])
    np.save("params/example_mir_y_popt.npy", popt[1])
    # mirrors.csv is named in the README but is not in the repository
    with open("mirrors.csv", "w") as f:
        f.write("sn,model,location,broken\nBPAA1034,AU_15000_MRE2,lpd_v3,False\n")
    sets = {"mapping": sorted(glob.glob(f"{MAP_IMG}/LEFT/*.png"), key=frame_no)}
    for plane in range(4):
        sets[f"plane_{plane}"] = [f for (p, _, f), ok in zip(pose_frames(), approved) if p == plane and ok]
    lefts = [f for v in sets.values() for f in v]
    replay = hw_standins.Replay([(f, f.replace("/LEFT/", "/RIGHT/")) for f in lefts])
    hw_standins.install(replay)
    with quiet(f"deploy_{tag}.log"):
        runpy.run_path(os.path.join(work, "deploy.py"), run_name="__main__")
    log = read_log(f"deploy_{tag}.log")
    points = np.array([[float(v) for v in m.split()] for m in
                       re.findall(r"3D point in laser frame:\s+\[\[([^\]]+)\]\]", log)])
    done = sorted(replay.commands)
    cmd = {i: np.array(replay.commands[i]) for i in done}
    p3 = dict(zip(done, points))
    np.savetxt(os.path.join(OUT, f"deploy_commands_{tag}.csv"),
               [[i, *steer_of(lefts[i]), *cmd[i], *p3[i]] for i in done], delimiter=",",
               header="frame,name_x,name_y,sent_x,sent_y,X,Y,Z", comments="")
    say(f"  {len(lefts)} image pairs replayed, {len(done)} mirror commands sent; first: {replay.wire[3:5]}")
    first = 0
    index = {}
    for part, files in sets.items():
        index[part] = [i for i in range(first, first + len(files)) if i in cmd]
        first += len(files)
    # commands of the pose scan are written before the range scale of the mirror (cam_data_collection.py:190);
    # the scale is not recorded, so it is estimated as one number from planes 0-3
    pose_i = [i for n, v in index.items() if n != "mapping" for i in v]
    nominal = np.array([steer_of(lefts[i]) for i in pose_i])
    sent = np.array([cmd[i] for i in pose_i])
    scale = float((nominal * sent).sum() / (nominal ** 2).sum())
    say(f"  range scale of the pose scans relative to the mapping scan, estimated: {scale:.3f}")
    held = []
    limit = np.abs(np.load(f"{MAP_NPY}/mapping_steers.npy")).max()
    for part, idx in index.items():
        k = 1.0 if part == "mapping" else scale
        true = np.array([steer_of(lefts[i]) for i in idx]) * k
        keep = np.abs(true).max(1) <= limit
        pts, snt = np.array([p3[i] for i in idx])[keep], np.array([cmd[i] for i in idx])[keep]
        mm = error_mm(pts, snt - true[keep], popt)
        if part != "mapping":
            held.append(mm)
        say(f"  {part:8s} n={len(mm):3d} depth {np.median(pts[:, 2]):5.0f} mm: steering error median {np.median(mm):5.2f} mm, "
            f"95 % {np.percentile(mm, 95):5.2f} mm, below {SPOT_RADIUS_MM:.0f} mm: {100 * (mm < SPOT_RADIUS_MM).mean():.0f} %")
        results[f"deploy {name} {part}"] = [len(mm), float(np.median(pts[:, 2])), float(np.median(mm)), float(np.percentile(mm, 95))]
    mm = np.concatenate(held)
    say(f"  P2 steering error on scans not used for the mapping (n={len(mm)}): median {np.median(mm):.2f} mm, 95 % "
        f"{np.percentile(mm, 95):.2f} mm; expectation median < {SPOT_RADIUS_MM:.0f} mm: "
        f"{'met' if np.median(mm) < SPOT_RADIUS_MM else 'NOT met'}")
    times = {k: 1000 * float(v) for k, v in re.findall(r"Average time for ([\w ]+):\s+([\d.e-]+)", log)}
    used = sum(v for k, v in times.items() if k not in ("capture", "steering"))
    say(f"  computing time per frame without camera and mirror: {used:.1f} ms (indicative; {times})")
    results[f"deploy {name}"] = dict(scale=scale, ms=times, heldout=[len(mm), float(np.median(mm)),
                                                                     float(np.percentile(mm, 95))])


def stage_fsk():
    say("\n== 6. FSK decoder of the robot firmware on a SYNTHETIC signal (host build of update_comms)")
    with open(os.path.join(REPO, "millimobile/src/main.c")) as f:
        source = f.read()
    section = source[source.index("#define N 16"):source.index("void robot_step(struct k_work *work);")]
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy(os.path.join(here, "fsk", "fsk_host.c"), ".")

    def build(name, text):
        with open("comms_section.h", "w") as f:
            f.write(text)
        subprocess.run(["gcc", "-O1", "-o", name, "fsk_host.c", "-lm"], check=True)

    build("fsk_released", section)
    build("fsk_p2p120", section.replace("#define P2P_MAX 40", "#define P2P_MAX 120"))
    want = {12.5: 2, 25.0: 3, 0.0: 1}
    sigma = 8.0 / 3.5  # Gaussian noise whose mean peak-to-peak range over the 16-sample buffer is the paper's 8 mV
    # The firmware's mV are half of the voltage at the ADC input (see fsk_host.c); both readings of the paper's mV are run.
    cases = (("fsk_released", 2, "main.c as released (P2P_MAX 40), mV as computed by the firmware"),
             ("fsk_p2p120", 2, "P2P_MAX 120 ('ORIG: 120'), mV as computed by the firmware"),
             ("fsk_released", 1, "main.c as released (P2P_MAX 40), mV = voltage at the ADC input"))
    for prog, scale, label in cases:
        say(f"  {label}: wrong decisions in % (12.5 Hz left | 25 Hz right | 0 Hz forward)")
        for p2p in (8, 12, 16, 20, 30, 45, 55):
            row = []
            for freq, col in want.items():
                done = subprocess.run([f"./{prog}", str(freq), str(p2p), f"{sigma:.4f}", "600", "1", str(scale)], check=True,
                                      capture_output=True, text=True)
                n = [int(v) for v in done.stdout.split()]
                row.append(100 * (1 - n[col] / n[0]))
            say(f"    {p2p:3d} mV (SNR {10 * np.log10(p2p / 8):5.1f} dB): " + " | ".join(f"{v:6.2f}" for v in row))
            results[f"{prog}_scale{scale}_{p2p}mV"] = row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="only the stages that need no images")
    args = parser.parse_args()
    if not os.path.isdir(TS):
        sys.exit(f"[demo] {TS} not found: mount the repository with -v \"$PWD\":/repo:ro")
    os.makedirs(OUT, exist_ok=True)
    work, lc, sc = setup_authors()
    stereo, chains = stage_shipped_points(lc)
    if not args.quick:
        own = stage_stereo(sc, stereo)
        approved, near, target = stage_detection(lc, stereo)
        stage_images_only(lc, own, approved, near, target)
        for name, (laser, popt) in chains.items():
            stage_deploy(work, name, laser, popt, approved)
    stage_fsk()
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(dict(checks=checks, results=results), f, indent=1)
    ok = all(checks.values())
    say(f"\n[demo] {sum(checks.values())}/{len(checks)} checks passed; outputs in {OUT}")
    if [name for name, passed in checks.items() if not passed] == ["C4 spot detection"]:
        say("[demo] note: only C4 failed; this is the known result (93.4 % found, limit 95 %), see docker/README_docker.md")
    say(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
