# Detector Pipeline, AprilTag Marker Poses and Camera Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `Detector = Callable[[Frame], Any]` in `arm_client.perception` with a typed detector interface built as a pipeline of stages (made by a factory from YAML), ship marker detection with the official AprilTag 3 library and per-marker pose, and add a calibration branch to the same pipeline: camera intrinsics from a ChArUco board, and eye-to-hand extrinsics `T_base_cam` with the robot.

**Architecture:** A `Detector` is any callable `Frame -> R` (`typing.Protocol`, so Charles's lambda detectors keep working). A `Pipeline` runs `Stage`s in list order; each stage reads the frame or one feature an earlier stage provides and writes one named feature, so the stages form a tree: the tracking branch (`markers` → `marker_poses`) and the calibration branch (`board`), both from the frame. `make_detector()` builds it from `configs/perception/detector.yaml`; stages tagged `branch: calibration` are only built when asked for. Solving a calibration is not per-frame work: `IntrinsicCalibration` and `HandEyeCalibration` collect views from the `board` feature and solve on demand; the result goes to `configs/perception/calibration.yaml`, which the pose stages then use instead of the factory intrinsics.

**Tech Stack:** Python 3.12, `apriltag` 3.4.5 (official AprilTag 3 C library + Python wrapper, conda-forge), OpenCV 4.13 (`cv2.aruco.CharucoDetector`, `cv2.calibrateCamera`, `cv2.calibrateHandEye`, `cv2.solvePnPGeneric`), NumPy, SciPy `Rotation` (already used by `Pose`), PyYAML, pytest.

**Spec:** the user's requests: 2026-12-11 "implement the detector interface, make it that line's type, then introduce our ArUco marker detector; make the detector a pipeline that a factory builds feature to feature"; 2026-12-14 "integrate existing libraries, especially if better; use the findings of the camera usage; add a branch (in the pipeline) that calibrates the camera". `SIM2REAL_PLAN.md` §2 Perception, work items 2 and 3.

## 1. Findings that shape this plan

### 1.1 Camera on the dev laptop (2026-12-14, D435 serial 327122077310, WSL2 + USB/IP)

| Finding | Consequence for this plan |
|---|---|
| Works only on a **USB 3 link** (USB-C to C cable): on USB 2 no frame arrives over USB/IP. User needs the `video` group for the RGB nodes. | Setup notes in Task 9 docs; no code. |
| Charles's `Camera` + `RealSenseSource`: **28.0 Hz at fps 30, 53.8 Hz at fps 60**, 0 dropped, 0 errors. | Detection budget: ≤ 18 ms per frame at 60 Hz. AprilTag (4–5 ms) fits; leave room. |
| **`Frame.latency` and `CameraSample.age()` are negative** (−13 ms at 30 Hz, −57 ms at 60 Hz): the RealSense `global_time` stamp and the WSL clock disagree. A negative age makes stale frames look fresh. | Task 0: reject impossible latencies (NaN, so `age()` counts from arrival). Calibration capture never uses `age()`; it waits for frames that **arrived** after the robot stopped (`Frame.received`, monotonic). |
| **Factory color intrinsics have zero distortion** (`dist = [0, 0, 0, 0, 0]`, fx 606.1, cx 309.7 at 640×480). | Pose error grows towards the image edges: the calibration branch (Tasks 6–7) and calibrated intrinsics in the pose stage (Task 4). |
| Auto exposure: a bright window in view blew out the image. | Tags need a fixed short exposure (`usb.exposure` in `camera.yaml`); checked by hand in Task 9. |

### 1.2 Tag detector libraries (benchmark 2026-12-14, synthetic 36h11 tags rendered with the D435 intrinsics, 60 views per case, 4 threads)

| Detector | Near 0.25–0.5 m, 4 cm tag: corner err / position err (median) | Far 0.8–1.2 m, 3 cm: detected | Blur 1 px + noise: position p95 | Time per 640×480 frame |
|---|---|---|---|---|
| `cv2.aruco`, subpix refine | 0.22 px / 1.32 mm | 49/60, rotation median 5.3° | 19.6 mm | 1.1 ms |
| `cv2.aruco`, AprilTag refine | 0.12 px / 0.18 mm | **11/60** | 2.5 mm | **75–95 ms** |
| `pupil_apriltags` (PyPI), decimate 2 | 0.07 px / 0.16 mm | 41/60 | 1.4 mm | 4.1 ms |
| **`apriltag` 3.4.5 (official, conda-forge), decimate 2** | **0.02 px / 0.04 mm** | 41/60 (decimate 1: 60/60, 12.5 ms) | 1.3 mm | **3.8–5.3 ms** |

**Choice: the official `apriltag`**: 3–10× better corners than `cv2.aruco`, the best of the AprilTag wrappers, 4–5 ms, on conda-forge for linux-64/win-64/osx (a pixi conda dependency, no PyPI build), and it solves with robostack humble + OpenCV 4.13. Two pinned facts from the measurements:
- its corners use (0, 0) = the top-left **corner** of the top-left pixel; OpenCV uses the pixel **centre**: subtract **0.5 px** (else a constant 0.7 px error);
- `detect()` returns `"lb-rb-rt-lt"`; in OpenCV order (TL, TR, BR, BL as the tag appears) that is **indices `[1, 0, 3, 2]`**.

`cv2.aruco` stays for what only it does: ChArUco boards for calibration. No `cv2.aruco` marker stage (worse in every case measured; add it as one more `markers` provider only if a non-AprilTag dictionary is ever needed). `pupil_apriltags` rejected: PyPI only, older core, less accurate here.

### 1.3 Calibration libraries

| Need | Chosen | Alternatives considered |
|---|---|---|
| Intrinsics | OpenCV ChArUco: `cv2.aruco.CharucoDetector.detectBoard` + `board.matchImagePoints` + `cv2.calibrateCamera` (partial views allowed, ids make corners unambiguous) | Plain chessboard (no partial views); `mrcal` (better uncertainty model, heavier, not needed for one camera); Intel's RealSense calibration tools (depth/on-chip, not the color distortion); ROS `camera_calibration` (GUI, chessboard, ROS nodes). |
| Eye-to-hand `T_base_cam` | `cv2.calibrateHandEye` (Park/Tsai/Daniilidis…) fed with base→gripper inverted, the standard eye-to-hand use | `easy_handeye2` (ROS 2 GUI on the same OpenCV solvers, needs the robot in TF and MoveIt; our pose comes from `Robot`/`FR3Kinematics`); `cv2.calibrateRobotWorldHandEye` (also solves target-on-gripper offset; keep as a fallback if the residual is high). |

### 1.4 The pipeline idea, revisited

Validity, readability, ease of development and performance as evaluated before still hold (a Python stage call costs ~0.03 µs; the budget is 18–33 ms). Two changes from the measurements and the calibration request:
1. **A tree, not a chain.** A stage names the feature it reads (`requires`); any earlier stage may provide it, and `None` means the frame. Branches cost nothing extra in the framework and keep calibration in the same pipeline, the same preview and the same config.
2. **Branches are switched at build time.** ChArUco detection costs milliseconds per frame, so the calibration branch is only built when asked (`make_detector(branches={"calibration"})`), never in the tracking loop.

Alternatives (plain composition, blackboard dict, ROS nodes) stay rejected for the reasons in the previous version of this plan (git `922413c`).

```
Frame ──┬─► [apriltags]   ─► markers      ─► [marker_poses] ─► marker_poses ─► (next plan) [block]
        │    apriltag 3.4.5    id + corners     solvePnPGeneric     T_cam_marker     T_base_cam, tag offset
        └─► [charuco] (branch: calibration) ─► board: corners, ids, T_cam_board
                                                 │
             IntrinsicCalibration.add(board) ────┤ solve() → K, dist      ─┐
             HandEyeCalibration.add(T_base_ee, board.T_cam_board)          ├─► configs/perception/calibration.yaml
                                                   solve() → T_base_cam  ─┘
```

### Out of scope (next plans)

`BlockTracker` stage (tag → block pose, tilt, slip), `fr3_gym` obs terms, automatic robot poses for hand-eye (capture is by hand here), depth.

## Global Constraints

- OpenCV is the pixi-locked `py-opencv 4.13.0`: `cv2.aruco.CharucoBoard`, `cv2.aruco.CharucoDetector`, `cv2.aruco.DICT_*`; never the removed `estimatePoseSingleMarkers`, `DetectorParameters_create`, `drawMarker`, `interpolateCornersCharuco`.
- `apriltag >=3.4.5,<4` from conda-forge, added to `[feature.humble.dependencies]` in `pixi.toml`. **`pixi add` re-locks every env, including `haptic`, which fetches the private `adl-python` over SSH: run it from a terminal with GitHub SSH access** (it fails in a shell without it).
- AprilTag corners → OpenCV: `corners = det["lb-rb-rt-lt"][[1, 0, 3, 2]] - 0.5` (TL, TR, BR, BL; pixel-centre origin).
- Marker object points, size `s` [m], TL, TR, BR, BL: `(-s/2, s/2, 0), (s/2, s/2, 0), (s/2, -s/2, 0), (-s/2, -s/2, 0)`; pose with `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE_SQUARE)`.
- Default tag family `tag36h11` (SIM2REAL_PLAN.md §2). Detector default `decimate: 2.0`, `threads: 4`.
- Detector and calibration modules import neither `rclpy` nor `pyrealsense2`. Only the CLI talks to `Robot`.
- Never use `CameraSample.age()` or `Frame.latency` for calibration capture; use `Frame.received` (monotonic).
- Units: metres, radians; 4×4 homogeneous `T_a_b` = pose of b in a.
- Charles's `src/arm_client/test/test_perception.py` keeps passing; Task 0 adds to it but changes none of its tests.
- Tests run without a camera or robot: `pixi run -e humble pytest src/arm_client/test/<file>.py` (`pytest.ini` uses `--import-mode=importlib`: test files cannot import each other; shared helpers go in the test file that needs them).

## Review Focus

1. **Negative or absurd camera latency** (clock offset) → `latency` is NaN, `age()` counts from arrival, a counter shows how often. Test: `test_impossible_latency_becomes_nan` (Task 0).
2. **IPPE pose flip** on a small or frontal tag (two near-equal solutions) → `MarkerPose.ambiguity` near 1 flags it. Test: `test_frontal_marker_reports_ambiguity` (Task 4).
3. **Calibration from too few or too similar views** → `solve()` raises with the count instead of returning a confident wrong K. Test: `test_intrinsics_need_enough_distinct_views` (Task 6).
4. **Hand-eye from poses that only translate, or only rotate about one axis** → degenerate; `solve()` refuses below 3 rotation axes spread. Test: `test_hand_eye_rejects_degenerate_motion` (Task 7).
5. **Calibrated intrinsics for another resolution** (calibrated at 640×480, run at 848×480) → the pose stage falls back to the frame's intrinsics and says so, never scales K silently. Test: `test_pose_stage_ignores_calibration_for_other_size` (Task 4).

---

## File Structure

| File | Responsibility |
|---|---|
| Modify `src/arm_client/arm_client/perception/sources.py` | `plausible_latency()`; `RealSenseSource` uses it (Task 0) |
| Create `src/arm_client/arm_client/perception/detection.py` | `Detector`, `Stage`, `Pipeline`, `STAGES`, `make_detector`, `detector_from_dict` |
| Create `src/arm_client/arm_client/perception/markers.py` | `Marker`, `MarkerPose`, `AprilTagStage`, `MarkerPoseStage`, `marker_object_points`, `draw_features` |
| Create `src/arm_client/arm_client/perception/calibration.py` | `CameraCalibration` (load/save YAML), `CharucoStage`, `BoardView`, `IntrinsicCalibration`, `HandEyeCalibration` |
| Modify `camera.py:30`, `__init__.py` | `Detector` import; exports |
| Create `configs/perception/detector.yaml` | default pipeline, both branches |
| Create `configs/perception/calibration.yaml` | written by the calibration commands (committed empty: `null` values) |
| Modify `pixi.toml`, `pixi.lock` | `apriltag` |
| Modify `src/arm_client/arm_client/cli.py` | `fr3 camera --detect`, `fr3 calibrate intrinsics|hand-eye` |
| Create `src/arm_client/test/test_detection.py`, `test_markers.py`, `test_calibration.py` | tests |

---

### Task 0: Impossible camera latency becomes NaN

**Files:** Modify `src/arm_client/arm_client/perception/sources.py` (`RealSenseSource._run`, `RosImageSource.read`); Test: `src/arm_client/test/test_perception.py` (new test only)

**Interfaces:**
- Produces: `plausible_latency(stamp: float, now: float, max_latency: float = 1.0) -> float` = `now - stamp` if `0 <= now - stamp <= max_latency`, else `nan`. Both sources compute `Frame.latency` through it and count the rejects in a new `clock_rejects: int` property (0 on `FrameSource`).

- [ ] **Step 1: Test** `test_impossible_latency_becomes_nan`: `plausible_latency(10.0, 10.02) == pytest.approx(0.02)`; `isnan(plausible_latency(10.0, 9.95))` (stamp in the future); `isnan(plausible_latency(10.0, 12.0))`; and a `Frame` with `latency=nan` gives `CameraSample.age()` counted from `received` (existing behaviour, assert it).
- [ ] **Step 2: Run, expect `ImportError: cannot import name 'plausible_latency'`.** `pixi run -e humble pytest src/arm_client/test/test_perception.py -v`
- [ ] **Step 3: Implement**; tell Charles in the commit message (his file).
- [ ] **Step 4: Run all of `test_perception.py`: pass.** By hand, with the D435 attached: `stats().summary()` shows `latency n/a` instead of negative values on WSL.
- [ ] **Step 5: Commit** `perception: impossible frame latencies (clock offset) become NaN`

---

### Task 1: The `Detector` interface

**Files:** Create `perception/detection.py`; Modify `perception/camera.py:22-30`, `perception/__init__.py`; Test: `src/arm_client/test/test_detection.py`

**Interfaces:**
- Produces: `@runtime_checkable class Detector(Protocol[R_co]): def __call__(self, frame: Frame) -> R_co: ...`, exported; `Camera(..., detector: Detector | None = None, ...)` unchanged in behaviour.

- [ ] **Step 1: Test** `test_functions_and_classes_are_detectors`: a class with `__call__(self, frame)`, and `lambda f: 1`, are `isinstance(..., Detector)`; `42` is not.
- [ ] **Step 2: Run, expect `ImportError: cannot import name 'Detector'`.**
- [ ] **Step 3: Implement**; `camera.py` line 30 becomes `from .detection import Detector` (keep `Callable`, still used by `on_sample`).
- [ ] **Step 4: Run `test_detection.py` + `test_perception.py`: pass.**
- [ ] **Step 5: Commit** `perception: Detector protocol replaces the Callable alias`

---

### Task 2: `Stage` and `Pipeline` (a tree of features)

**Files:** Modify `perception/detection.py`; Test: `test_detection.py`

**Interfaces:**
- Produces:
  - `class Stage(Protocol)`: `requires: str | None` (feature read; `None` = the frame only), `provides: str`, `__call__(self, frame: Frame, upstream: Any) -> Any` (`upstream` = `features[requires]`, or `None`).
  - `class Pipeline`: `__init__(self, stages: Sequence[Stage])`, `ValueError` if empty, if a `requires` is not provided by an **earlier** stage, or if two stages provide the same name; `__call__(frame) -> dict[str, Any]` = `{provides: output}` in stage order; `stages: tuple`.

- [ ] **Step 1: Tests**

```python
def test_pipeline_passes_features_in_order_and_keeps_all():
    out = Pipeline([_stage(None, "a", lambda f, u: 2), _stage("a", "b", lambda f, u: u * 10)])(FRAME)
    assert out == {"a": 2, "b": 20} and list(out) == ["a", "b"]

def test_pipeline_branches_read_any_earlier_feature():
    out = Pipeline([_stage(None, "a", lambda f, u: 1), _stage(None, "c", lambda f, u: 5),
                    _stage("a", "b", lambda f, u: u + 1)])(FRAME)
    assert out == {"a": 1, "c": 5, "b": 2}

def test_pipeline_rejects_missing_feature_and_duplicates():
    with pytest.raises(ValueError, match="'b'.*requires 'x'"): Pipeline([_stage(None, "a"), _stage("x", "b")])
    with pytest.raises(ValueError, match="'a'"): Pipeline([_stage(None, "a"), _stage("a", "a")])
    with pytest.raises(ValueError): Pipeline([])
```

`_stage(requires, provides, fn=lambda f, u: None)`: a tiny class in the test file; `FRAME`: a 4×4 mono `Frame`.

- [ ] **Step 2: Run, expect `ImportError: cannot import name 'Pipeline'`.**
- [ ] **Step 3: Implement.** Message format: `"stage 'b' requires 'x', not provided by an earlier stage"`.
- [ ] **Step 4: Run: pass.**
- [ ] **Step 5: Commit** `perception: Pipeline of feature stages, with branches`

---

### Task 3: `AprilTagStage` (markers) with the official library

**Files:** Modify `pixi.toml`, `pixi.lock`; Create `perception/markers.py`; Test: `src/arm_client/test/test_markers.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Marker: id: int; corners: NDArray` (`(4, 2)` float px, TL, TR, BR, BL, OpenCV pixel-centre origin); `margin: float` (decision margin).
  - `class AprilTagStage`: `requires = None`, `provides = "markers"`; `__init__(self, family: str = "tag36h11", decimate: float = 2.0, threads: int = 4, blur: float = 0.0, refine_edges: bool = True, min_margin: float = 0.0)`; `__call__(frame, upstream) -> list[Marker]`, sorted by id, detections with `margin < min_margin` dropped. Unknown family → `ValueError` at construction.
  - `marker_object_points(size: float) -> NDArray` `(4, 3)`.
- Test helpers in `test_markers.py` (`test_calibration.py` copies what it needs): `pose(t, rpy) -> 4×4`; `render_tag(marker_id, size, T_cam_tag, intr) -> (image, corners)`: renders `cv2.aruco.generateImageMarker(DICT_APRILTAG_36h11, id, 400)` with a 100 px white quiet zone at 4× resolution onto a grey 140 background (`warpPerspective`, `BORDER_TRANSPARENT`), area-downsamples to 640×480, adds Gaussian noise σ 2; ground-truth corners from `cv2.projectPoints(marker_object_points(size), T_cam_tag, K)`. **The tag faces the camera when `T_cam_tag` rotates 180° about x** (`rpy=(pi, 0, 0)` frontal); a rotation near identity shows its back (mirrored, undecodable).

- [ ] **Step 1: Add the dependency** (terminal with GitHub SSH access): `pixi add --feature humble "apriltag>=3.4.5,<4"`. Check: `pixi run -e humble python -c "import apriltag, rclpy, cv2"`.
- [ ] **Step 2: Tests**

```python
def test_detects_rendered_tag_with_opencv_corner_convention():
    T = pose(t=(0.02, -0.01, 0.40), rpy=(np.pi + 0.3, -0.2, 0.1))
    img, corners = render_tag(7, 0.04, T, INTR)
    (m,) = AprilTagStage()(frame(img), None)
    assert m.id == 7
    np.testing.assert_allclose(m.corners, corners, atol=0.15)   # measured 0.02 px median; 0.7 px if the 0.5 shift or the order is wrong

def test_blank_frame_gives_no_markers(): ...                     # grey 140 + noise → []
def test_marker_cut_by_image_border_is_not_detected(): ...       # t=(0.21, 0, 0.40): centre at x≈630 px → []
def test_color_frame_and_two_tags_sorted_by_id(): ...            # BGR input, ids 9 and 3 → [3, 9]
def test_unknown_family_raises(): ...                            # AprilTagStage(family="tag99h9") → ValueError
```

- [ ] **Step 3: Run, expect `ModuleNotFoundError: arm_client.perception.markers`.**
- [ ] **Step 4: Implement.** One `apriltag.apriltag(family, threads=, decimate=, blur=, refine_edges=)` per stage, built in `__init__`; input `frame.gray()` made C-contiguous (`np.ascontiguousarray`); corners per the Global Constraints.
- [ ] **Step 5: Run: pass. Commit** `perception: AprilTag stage (official apriltag 3.4.5)`

---

### Task 4: `MarkerPoseStage` (marker_poses)

**Files:** Modify `perception/markers.py`; Test: `test_markers.py`

**Interfaces:**
- Consumes: `Marker`, `marker_object_points` (Task 3); `CameraCalibration` (Task 6 defines it; here only its fields `width: int`, `height: int`, `K`, `dist`, as a duck-typed object, `None` allowed).
- Produces:
  - `@dataclass(frozen=True) class MarkerPose: id: int; T_cam_marker: NDArray` (4×4); `size: float`; `error: float` (RMS reprojection [px]); `ambiguity: float` (best / second reprojection error, 0..1, ~1 = ambiguous).
  - `class MarkerPoseStage`: `requires = "markers"`, `provides = "marker_poses"`; `__init__(self, marker_size: float | None = None, sizes: dict[int, float] | None = None, calibration=None)`; `ValueError` if neither size is given or a size ≤ 0; `__call__(frame, markers) -> list[MarkerPose]` in marker order, ids without a size skipped. Intrinsics: `calibration.K/dist` when `(calibration.width, calibration.height) == (frame.intrinsics.width, frame.intrinsics.height)`, else the frame's (logged once).

- [ ] **Step 1: Tests**

```python
def test_pose_of_rendered_tag_matches_truth():                    # Pipeline([AprilTagStage(), MarkerPoseStage(marker_size=0.04)])
    ...  # t=(0.02,-0.01,0.40), rpy=(pi+0.5,-0.3,0.2): position within 1 mm, rotation within 0.5°, error < 0.3, ambiguity < 0.5
def test_pose_from_exact_corners_is_exact(): ...                  # projected corners in → T out, atol 1e-6
def test_pose_uses_per_id_size_and_skips_unknown_size(): ...      # sizes={1: 0.06}, ids 1, 2 → one pose, id 1
def test_frontal_marker_reports_ambiguity(): ...                  # 3 cm tag frontal at 0.8 m → ambiguity > 0.5
def test_pose_stage_uses_matching_calibration(): ...              # corners projected with dist=(0.1,-0.05,0,0,0); calibration with that dist → exact; without → off by > 1 mm
def test_pose_stage_ignores_calibration_for_other_size(): ...     # calibration 848×480, frame 640×480 → frame intrinsics used
```

- [ ] **Step 2: Run, expect `ImportError: cannot import name 'MarkerPoseStage'`.**
- [ ] **Step 3: Implement.** `cv2.solvePnPGeneric(obj, corners, K, dist or None, flags=cv2.SOLVEPNP_IPPE_SQUARE)` returns 2 solutions sorted by `reprojectionError`: keep the first; `ambiguity = err[0] / err[1]` (1.0 if `err[1] == 0`, 0.0 with one solution).
- [ ] **Step 4: Run: pass.** If the ambiguity case sits near 0.5, move the tag farther, not the threshold; write the measured value in the test.
- [ ] **Step 5: Commit** `perception: marker pose stage (IPPE square, ambiguity, calibrated intrinsics)`

---

### Task 5: Factory, branches and default config

**Files:** Modify `perception/detection.py`, `perception/__init__.py`; Create `configs/perception/detector.yaml`; Test: `test_detection.py`

**Interfaces:**
- Consumes: `Pipeline` (Task 2), `AprilTagStage`, `MarkerPoseStage` (Tasks 3–4), `CharucoStage`, `CameraCalibration.load` (Task 6; the registry entry for `charuco` lands in Task 6).
- Produces: `STAGES: dict[str, type]` (imported lazily inside `detector_from_dict` to avoid an import cycle); `default_detector_path() -> Path`; `detector_from_dict(data: dict, branches: Collection[str] = (), calibration=None) -> Pipeline`; `make_detector(path=None, branches=(), calibration="default") -> Pipeline` (`"default"` loads `configs/perception/calibration.yaml` if it holds intrinsics, `None` = factory intrinsics). Stage keys: `type`, optional `branch`, the rest are constructor arguments; `calibration` is passed to stages whose constructor takes it. Stages with a `branch` not in `branches` are left out.

```yaml
# configs/perception/detector.yaml: stages run top to bottom; each reads the frame or one earlier feature.
# `type` picks the stage, `branch` (optional) builds it only on request (fr3 calibrate), other keys are its arguments.
stages:
  - type: apriltags                # → markers
    family: tag36h11
    decimate: 2.0                  # 1.0: detects ~2x farther, 3x slower (12 ms)
    threads: 4
  - type: marker_poses             # markers → marker_poses (T_cam_marker)
    marker_size: null              # [m] black square edge, measured on the print
    sizes: {}                      # {id: size [m]}
  - type: charuco                  # → board (corners, ids, T_cam_board)
    branch: calibration
    squares: [7, 5]                # columns, rows
    square_size: null              # [m], measured on the print
    marker_size: null              # [m]
    dictionary: DICT_5X5_100       # not 36h11: board ids must not collide with the tracking tags
```

- [ ] **Step 1: Tests**
  - `test_repo_detector_config_needs_measured_sizes`: `make_detector()` raises `ValueError` matching `marker_size` (repo default is `null` until the print is measured).
  - `test_branches_are_built_only_on_request`: with sizes filled in via `detector_from_dict`, default → provides `["markers", "marker_poses"]`; `branches={"calibration"}` → `["markers", "marker_poses", "board"]`.
  - `test_make_detector_rejects_bad_order_and_unknown_keys`: `marker_poses` first → `ValueError` naming it; `type: nope`; an unknown argument (`threshold: 3`) → message names it; top-level key other than `stages` → `ValueError`.
  - `test_pipeline_on_blank_frame_returns_empty_features`: `Camera(BlankSource(), detector=det)` (local stub `FrameSource`: `read()` sleeps 10 ms, returns a grey 480×640 `Frame`) → `sample.result == {"markers": [], "marker_poses": []}`, `stats().errors == 0`.
- [ ] **Step 2: Run, expect `ImportError: cannot import name 'make_detector'`.**
- [ ] **Step 3: Implement.** Constructor `TypeError` → `ValueError(f"stage {i} ({type}): {e}")`. Export `Pipeline`, `Stage`, `make_detector`, `Marker`, `MarkerPose`, `AprilTagStage`, `MarkerPoseStage`; one docstring line in `__init__.py`.
- [ ] **Step 4: Run all perception tests: pass.**
- [ ] **Step 5: Commit** `perception: make_detector builds the pipeline and its branches from detector.yaml`

---

### Task 6: Calibration branch: ChArUco stage and intrinsics

**Files:** Create `perception/calibration.py`, `configs/perception/calibration.yaml`; Modify `perception/detection.py` (`STAGES["charuco"]`); Test: `src/arm_client/test/test_calibration.py`

**Interfaces:**
- Produces:
  - `@dataclass class CameraCalibration`: `width: int | None`, `height: int | None`, `K: NDArray | None`, `dist: NDArray | None`, `rms: float | None`, `T_base_cam: NDArray | None`, `hand_eye_residual: dict | None` (`{"position_mm": float, "rotation_deg": float}`), `serial: str | None`, `date: str | None`; `has_intrinsics` / `has_extrinsics` properties; `load(path=None) -> CameraCalibration` (default `configs/perception/calibration.yaml`; all-`null` file → empty calibration); `save(path=None)` (lists in YAML, `date` ISO, never touches other keys).
  - `@dataclass(frozen=True) class BoardView`: `corners: NDArray (N, 2)`, `ids: NDArray (N,)`, `object_points: NDArray (N, 3)`, `image_size: (w, h)`, `T_cam_board: NDArray | None` (4×4, only when intrinsics are known and N ≥ 6).
  - `class CharucoStage`: `requires = None`, `provides = "board"`; `__init__(self, squares=(7, 5), square_size=None, marker_size=None, dictionary="DICT_5X5_100", calibration=None)`, `ValueError` if a size is missing or `marker_size >= square_size`; `__call__(frame, upstream) -> BoardView | None` (None below 6 corners). `board_image(px_per_m=..., margin=...) -> NDArray` to print the board.
  - `class IntrinsicCalibration`: `__init__(self, min_views: int = 15, min_corners: int = 12)`; `add(view: BoardView) -> bool` (False when the view is too close to one already kept: board centre within 5 % of the image width **and** board tilt within 10°, or too few corners); `n_views: int`; `solve(flags=0) -> CameraCalibration` (`cv2.calibrateCamera`, raises `ValueError` with the counts when `n_views < min_views`; sets `width`, `height`, `K`, `dist`, `rms`).
- `configs/perception/calibration.yaml`: every key above with `null`, and a comment: "written by `fr3 calibrate`; do not edit by hand".

- [ ] **Step 1: Tests** (synthetic: render the board from `CharucoStage.board_image()` like `render_tag`, with a known K and `dist=(0.08, -0.12, 0, 0, 0)` applied by rendering through `cv2.projectPoints` + `cv2.remap`, or simpler: project the board's corner points directly and build `BoardView`s, no image, for the solver tests)
  - `test_charuco_stage_finds_board_corners_and_pose`: rendered board, 7×5, 30 mm squares → ≥ 20 corners within 0.3 px; with calibration given, `T_cam_board` within 2 mm.
  - `test_intrinsics_recovered_from_synthetic_views`: 20 projected views (random poses, tilt 10–40°, distance 0.3–0.7 m), K and dist known → `solve()` fx within 0.5 %, dist k1 within 0.01, rms < 0.1.
  - `test_intrinsics_need_enough_distinct_views`: the same view 20 times → `add` keeps 1; `solve()` raises `ValueError` matching `"1 of 15"`.
  - `test_calibration_yaml_round_trip`: save → load equal; the repo file loads as empty (`has_intrinsics is False`).
- [ ] **Step 2: Run, expect `ModuleNotFoundError: arm_client.perception.calibration`.**
- [ ] **Step 3: Implement.** `cv2.aruco.CharucoBoard((cols, rows), square_size, marker_size, dictionary)`, `cv2.aruco.CharucoDetector(board).detectBoard(gray)` → `charucoCorners, charucoIds`; `board.matchImagePoints(corners, ids)` → object/image points; `T_cam_board` with `cv2.solvePnP` (`SOLVEPNP_ITERATIVE`). Add `"charuco": CharucoStage` to `STAGES`.
- [ ] **Step 4: Run: pass.**
- [ ] **Step 5: Commit** `perception: calibration branch: ChArUco stage and camera intrinsics`

---

### Task 7: Eye-to-hand `T_base_cam`

**Files:** Modify `perception/calibration.py`; Test: `test_calibration.py`

**Interfaces:**
- Consumes: `BoardView.T_cam_board` (Task 6).
- Produces: `class HandEyeCalibration`: `__init__(self, min_poses: int = 10)`; `add(T_base_ee: NDArray, T_cam_board: NDArray) -> None`; `n_poses`; `solve(method=cv2.CALIB_HAND_EYE_PARK) -> tuple[NDArray, dict]` = `(T_base_cam, {"position_mm", "rotation_deg"})`, residual = spread of the implied `T_ee_board` over all poses (it must be constant: the board is fixed on the hand). Raises `ValueError` below `min_poses`, or when the rotations between poses span fewer than 2 independent axes with ≥ 15° each (degenerate).
- Eye-to-hand with OpenCV's eye-in-hand solver: pass `R/t_gripper2base` := inverse of `T_base_ee` (i.e. `T_ee_base`), `R/t_target2cam` := `T_cam_board`; the returned `cam2gripper` is then `T_base_cam`.

- [ ] **Step 1: Tests**
  - `test_hand_eye_recovers_camera_pose`: known `T_base_cam` and `T_ee_board`, 15 random hand poses (rotations ±30° about all axes, positions in a 30 cm box), `T_cam_board = inv(T_base_cam) @ T_base_ee @ T_ee_board` plus noise 0.5 mm / 0.2° → `T_base_cam` within 2 mm, 0.5°; residual position < 2 mm.
  - `test_hand_eye_rejects_degenerate_motion`: 15 poses rotating only about z → `ValueError` matching `"rotation"`.
  - `test_hand_eye_needs_enough_poses`: 5 poses → `ValueError` matching `"5 of 10"`.
- [ ] **Step 2: Run, expect `ImportError: cannot import name 'HandEyeCalibration'`.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run: pass.** If PARK misses 2 mm, compare `CALIB_HAND_EYE_TSAI` / `DANIILIDIS` in the test before loosening it; keep the best as default.
- [ ] **Step 5: Commit** `perception: eye-to-hand calibration (T_base_cam)`

---

### Task 8: `fr3 calibrate` commands

**Files:** Modify `src/arm_client/arm_client/cli.py`; Test: `src/arm_client/test/test_cli.py` if it exists, else `test_calibration.py`

**Interfaces:**
- Consumes: `make_detector(branches={"calibration"})`, `IntrinsicCalibration`, `HandEyeCalibration`, `CameraCalibration`, `Camera`, `Robot.wait_until_ready()`, `Robot.fk()` (`Pose`: `position`, `orientation` as SciPy `Rotation`).
- Produces:
  - `fr3 calibrate intrinsics [--views 20] [--source usb|ros] [--print-board PATH]` (offline: in `OFFLINE`): window with the board corners drawn and "kept N/20"; a view is offered every 0.5 s, `IntrinsicCalibration.add` decides; at N views: solve, print K, dist, rms, ask `save? [y/N]`, then `CameraCalibration.save()` keeping any existing `T_base_cam` (warn that it is now stale). `--print-board PATH` writes `board_image()` as PNG and exits.
  - `fr3 calibrate hand-eye [--poses 12]` (needs the robot; nothing moves by itself): the user moves the hand (Desk guiding or `fr3 teleop` in another terminal), presses Enter at each pose; the command reads `robot.fk()` twice 0.2 s apart (refuses if it moved > 1 mm or 0.5°), then waits for **two** camera samples whose `frame.received` is after the Enter (never `age()`), adds the second. After the last pose: solve, print `T_base_cam` and the residual, ask `save? [y/N]`. Needs intrinsics in `calibration.yaml` first, else exits with "run fr3 calibrate intrinsics first".
- [ ] **Step 1: Tests** (no camera, no robot): parser accepts both subcommands; `intrinsics` is in `OFFLINE`; `hand-eye` without intrinsics exits 1 with that message (fake `connect_fn`); `--print-board` writes a PNG of the board size.
- [ ] **Step 2: Run, fail. Step 3: Implement. Step 4: Run: pass.**
- [ ] **Step 5: By hand, D435 attached:** print the board (`--print-board`, 100 % scale, measure a square), fill `square_size`, `marker_size` in `detector.yaml`, run `fr3 calibrate intrinsics`, expect rms < 0.5 px and distortion no longer zero. Hand-eye on the robot PC only.
- [ ] **Step 6: Commit** `fr3 calibrate: camera intrinsics and eye-to-hand T_base_cam`

---

### Task 9: `fr3 camera --detect` preview and docs

**Files:** Modify `perception/markers.py` (`draw_features`), `cli.py` (`cmd_camera` ~:194, parser ~:322, usage line :15), `CLAUDE.md` (perception row), `SIM2REAL_PLAN.md` (Perception items 2–3: done, `BlockTracker` next), `docs/getting-started.md` (camera on WSL2: USB 3 link, `usbipd attach --wsl --busid <id>`, `video` group, kernel with USB/IP built in)

**Interfaces:**
- Produces: `draw_features(image, features: dict, intrinsics) -> NDArray` (BGR copy: marker outlines and ids for `markers`, `cv2.drawFrameAxes` at half the size for each of `marker_poses`, ChArUco corners for `board`); `fr3 camera --detect [--detector PATH]`.

- [ ] **Step 1: Test** `test_draw_features_draws_on_a_copy`: rendered tag → output `(480, 640, 3)`, differs from the input, input unchanged.
- [ ] **Step 2: Run, fail. Step 3: Implement**; `make_detector` `ValueError` → `fr3 camera: ...`, exit 1. `--no-window` prints ids and distances once a second.
- [ ] **Step 4: Run all perception tests: pass. By hand:** `pixi run -e humble fr3 camera --detect` with a printed 36h11 tag and a fixed `usb.exposure`: tag outlined with axes; `detect` ≲ 6 ms in the overlay; distance vs a ruler within ~1 cm (factory intrinsics) or ~3 mm (calibrated).
- [ ] **Step 5: Commit** `fr3 camera --detect: marker and board preview; camera setup docs`
