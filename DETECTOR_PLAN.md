# Detector Interface and ArUco/AprilTag Marker Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `Detector = Callable[[Frame], Any]` in `arm_client.perception` with a typed detector interface, built as a pipeline of stages made by a factory from a YAML file, and ship its first stages: AprilTag 36h11 marker detection (`cv2.aruco`) and per-marker pose (`solvePnPGeneric` IPPE_SQUARE).

**Architecture:** A `Detector` is any callable `Frame -> R` (a `typing.Protocol`, so Charles's lambda detectors keep working). A `Pipeline` is one such detector: it runs `Stage`s in order, each stage turning the previous stage's feature into the next (`markers` → `marker_poses`), and returns every stage's output by name. `make_detector(path)` builds a pipeline from `configs/perception/detector.yaml` through a registry of stage types, and checks at build time that each stage gets the feature it needs.

**Tech Stack:** Python 3.12, OpenCV 4.13 (`cv2.aruco.ArucoDetector`, `cv2.solvePnPGeneric`), NumPy, PyYAML, pytest. No new dependencies.

**Spec:** this document's section 1 (the user's request on 2026-12-11: "implement the detector interface, make it that line's type, then introduce our ArUco marker detector; make the detector a pipeline that a factory builds feature to feature") and `SIM2REAL_PLAN.md` §2 Perception, work item 2.

## 1. Design evaluation

### The idea: a pipeline of stages built by a factory, feature to feature

```
Frame ─► [aruco_markers] ─► list[Marker] ─► [marker_poses] ─► list[MarkerPose] ─► (later) [block] ─► BlockEstimate
          gray, cv2.aruco      id + 4 corners    solvePnPGeneric        T_cam_marker        T_base_cam, tag offset
```

| Criterion | Verdict |
|---|---|
| **Validity** | Sound. The work splits into steps with different inputs: corners need only the image; pose needs intrinsics and the tag size; the block estimate (next plan) needs `T_base_cam` and the tag-on-block offset. Each step can be tested alone (synthetic corners → pose without rendering), and stages are swappable: `pupil_apriltags` corners, a depth plane fit, or a learned detector replace one stage without touching the others. The one trap: consumers need intermediate features, not only the last one (the preview draws corners, calibration wants raw marker poses, the tracker wants the block). So the pipeline returns **every** stage's output by name, not only the final one. |
| **Ease to understand** | Good while the chain is a straight line with a few stages and the YAML reads top to bottom. The cost is indirection: a reader of `camera.yaml` + `detector.yaml` must know the registry maps `type: marker_poses` to `MarkerPoseStage`. Kept small by: one registry dict next to the stages, a stage's YAML keys being its constructor arguments, and build-time errors that name the stage and the missing feature. |
| **Ease to develop** | Good. A new stage is one class with `requires`, `provides`, `__call__(frame, upstream)`, one registry line, one test. Stages are tested on hand-made inputs. The build-time feature check catches wrong order in the YAML before the camera starts. |
| **Performance** | Not a concern. Measured on this machine (OpenCV 4.5.4, 640×480, one tag): `detectMarkers` 0.8–0.9 ms (3.1 ms with `CORNER_REFINE_APRILTAG`), `solvePnP` IPPE_SQUARE 11 µs per tag, a Python stage call ~0.03 µs. The frame budget is 33 ms (30 Hz) or 17 ms (60 Hz). The pipeline adds no copies: stages pass Python objects, the gray image is computed once. Detection on cluttered real images will be slower (more candidate quads); measure with `fr3 camera --detect` and `CameraStats.detect_mean`. |

### Alternatives

| Approach | What it is | For | Against |
|---|---|---|---|
| **A. Plain composition** | `MarkerDetector(frame) -> list[MarkerPose]` as one class; `BlockTracker(markers=MarkerDetector(...))` wraps it in code; a one-function `make_detector` like `make_source`. | Least code, fully typed, nothing to learn. | Each new combination is new code; intermediates must be added to result types by hand; no YAML-swappable stages. The right choice if the chain stays at 2–3 fixed steps. |
| **B. Typed pipeline with a registry (chosen)** | This plan. | Swappable, testable stages; all intermediates kept; YAML-configured. | ~80 lines of framework; the result is a dict keyed by feature name (types checked at build, not by the type checker). |
| **C. Blackboard / feature dict** | Every stage reads and writes named keys in a shared dict (MediaPipe-graph style), any stage may use any earlier key. | Branches and joins (e.g. depth + tags → plane fit). | Untyped, ordering bugs at runtime, hard to read. Not needed for a straight chain; B grows into it if a stage ever needs two inputs (`requires` becomes a tuple). |
| **D. ROS nodes** | `apriltag_ros` / `image_proc` on the mini-PC, pose on a topic. | Off-the-shelf. | Rejected in `SIM2REAL_PLAN.md`: processing stays on the client (no load next to the 1 kHz loop, one place to measure latency). |
| **E. Other tag library** | `pupil_apriltags` (the AprilTag 3 C library) instead of `cv2.aruco`. | Often faster and more robust on AprilTags, decimation option. | A new dependency. With B it is one more stage type (`apriltag_markers`) producing the same `markers` feature; add only if `cv2.aruco` misses tags at stage 0b. |

**Decision:** B, kept thin: a straight chain, one input feature per stage, outputs by name, the registry in one place. If the user prefers A, Tasks 2 and 5 shrink to a direct `MarkerDetector` class and a one-function factory; Tasks 1, 3 and 4 stay as they are.

### Out of scope (next plans)

`BlockTracker` stage (tag → block pose, tilt, slip: needs `T_base_cam`), extrinsic calibration, `fr3_gym` obs terms, `pupil_apriltags`.

## Global Constraints

- OpenCV is the pixi-locked `py-opencv 4.13.0`: use `cv2.aruco.ArucoDetector`, `cv2.aruco.DetectorParameters`, `cv2.aruco.generateImageMarker`; never the removed `estimatePoseSingleMarkers` / `DetectorParameters_create` / `drawMarker`.
- Default dictionary `DICT_APRILTAG_36h11` (SIM2REAL_PLAN.md §2).
- Marker object points, in the order `cv2.aruco` returns corners (top-left, top-right, bottom-right, bottom-left), size `s` [m]: `(-s/2, s/2, 0), (s/2, s/2, 0), (s/2, -s/2, 0), (-s/2, -s/2, 0)`; pose solved with `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE_SQUARE)`.
- Detector modules import neither `rclpy` nor `pyrealsense2` (same rule as `frames.py`).
- Units: metres, radians, 4×4 homogeneous `T_a_b` (pose of b in a), as in `arm_client`.
- No new dependencies. Charles's existing `src/arm_client/test/test_perception.py` keeps passing unchanged.
- Tests run without a camera: `pixi run -e humble pytest src/arm_client/test/<file>.py`. **pixi is not installed on the dev machine as of 2026-12-11; install it first (`curl -fsSL https://pixi.sh/install.sh | bash`, then `pixi install`, `pixi run setup-colcon`).**

## Review Focus

1. **No marker in view** → every stage returns an empty list, the sample is still produced (fresh `age()`, empty result), no exception counted. Test: `test_pipeline_on_blank_frame_returns_empty_features` (Task 5).
2. **IPPE pose flip** (a small or frontal tag has two near-equal solutions; the tilt sign can flip between frames) → `MarkerPose.ambiguity` = best/second reprojection error, close to 1 means ambiguous. Test: `test_frontal_marker_reports_ambiguity` (Task 4).
3. **Tag partly out of the image or occluded by the fingertip** → not detected, never a pose from 3 corners. Test: `test_marker_cut_by_image_border_is_not_detected` (Task 3).
4. **Wrong marker size for an id** (fingertip tag vs block tag sizes differ) → per-id `sizes` win over `marker_size`; an id without either is skipped, not given a wrong distance. Test: `test_pose_uses_per_id_size_and_skips_unknown_size` (Task 4).
5. **Stages in the wrong order or an unknown key in `detector.yaml`** → `make_detector` raises `ValueError` naming the stage, before the camera starts. Test: `test_make_detector_rejects_bad_order_and_unknown_keys` (Task 5).

---

## File Structure

| File | Responsibility |
|---|---|
| Create `src/arm_client/arm_client/perception/detection.py` | `Detector` protocol, `Stage` protocol, `Pipeline`, `STAGES` registry, `make_detector`, `default_detector_path` |
| Create `src/arm_client/arm_client/perception/markers.py` | `Marker`, `MarkerPose`, `ArucoMarkerStage`, `MarkerPoseStage`, `marker_object_points`, `draw_markers` |
| Modify `src/arm_client/arm_client/perception/camera.py:30` | `Detector` imported from `detection.py` instead of the alias |
| Modify `src/arm_client/arm_client/perception/__init__.py` | exports |
| Create `configs/perception/detector.yaml` | default pipeline |
| Modify `src/arm_client/arm_client/cli.py` (`cmd_camera`, parser at :322) | `fr3 camera --detect` |
| Create `src/arm_client/test/test_detection.py` | pipeline, factory, interface tests |
| Create `src/arm_client/test/test_markers.py` | stage tests on synthetic rendered tags |

---

### Task 1: The `Detector` interface

**Files:**
- Create: `src/arm_client/arm_client/perception/detection.py`
- Modify: `src/arm_client/arm_client/perception/camera.py:22-30` (drop `Callable[[Frame], Any]` alias, import `Detector`)
- Modify: `src/arm_client/arm_client/perception/__init__.py`
- Test: `src/arm_client/test/test_detection.py`

**Interfaces:**
- Produces: `class Detector(Protocol[R_co]): def __call__(self, frame: Frame) -> R_co: ...` (runtime-checkable), exported from `arm_client.perception`; `Camera.__init__(..., detector: Detector | None = None, ...)` unchanged in behavior.

- [ ] **Step 1: Write the failing test**

```python
from arm_client.perception import Camera, Detector, Frame, Intrinsics

def test_functions_and_classes_are_detectors():
    class Mean:
        def __call__(self, frame: Frame) -> float:
            return float(frame.image.mean())
    assert isinstance(Mean(), Detector)
    assert isinstance(lambda f: 1, Detector)
    assert not isinstance(42, Detector)
```

- [ ] **Step 2: Run it, expect `ImportError: cannot import name 'Detector'`**

Run: `pixi run -e humble pytest src/arm_client/test/test_detection.py -v`

- [ ] **Step 3: Implement `Detector` in `detection.py`; in `camera.py` replace line 30 with `from .detection import Detector` and drop the unused `Callable`/`Any` imports only if nothing else uses them (`on_sample` still uses `Callable`). Add `Detector` to `__init__.py` `__all__`.**

- [ ] **Step 4: Run `test_detection.py` and `test_perception.py`; both pass (Charles's lambda detectors unchanged)**

Run: `pixi run -e humble pytest src/arm_client/test/test_detection.py src/arm_client/test/test_perception.py -v`

- [ ] **Step 5: Commit** `perception: Detector protocol replaces the Callable alias`

---

### Task 2: `Stage` and `Pipeline`

**Files:**
- Modify: `src/arm_client/arm_client/perception/detection.py`
- Test: `src/arm_client/test/test_detection.py`

**Interfaces:**
- Consumes: `Detector`, `Frame` (Task 1).
- Produces:
  - `class Stage(Protocol)`: attributes `requires: str | None` (feature it reads; `None` = only the frame), `provides: str` (feature name it writes); `__call__(self, frame: Frame, upstream: Any) -> Any` (`upstream` = output of the stage providing `requires`, `None` when `requires is None`).
  - `class Pipeline` (a `Detector[dict[str, Any]]`): `__init__(self, stages: Sequence[Stage])` raises `ValueError` if the list is empty, a stage's `requires` is not provided by an earlier stage, or two stages provide the same name; `__call__(frame) -> dict[str, Any]` = `{stage.provides: output}` in stage order; `stages` attribute (tuple).

- [ ] **Step 1: Write the failing tests**

```python
def test_pipeline_passes_features_in_order_and_keeps_all():
    a = _stage(None, "a", lambda frame, up: 2)
    b = _stage("a", "b", lambda frame, up: up * 10)
    out = Pipeline([a, b])(FRAME)
    assert out == {"a": 2, "b": 20} and list(out) == ["a", "b"]

def test_pipeline_rejects_missing_feature_and_duplicates():
    with pytest.raises(ValueError, match="'b'.*requires 'x'"):
        Pipeline([_stage(None, "a"), _stage("x", "b")])
    with pytest.raises(ValueError, match="'a'"):
        Pipeline([_stage(None, "a"), _stage("a", "a")])
    with pytest.raises(ValueError):
        Pipeline([])

def test_pipeline_is_a_detector_for_camera():
    assert isinstance(Pipeline([_stage(None, "a")]), Detector)
```

`_stage(requires, provides, fn=lambda f, u: None)` is a test helper returning a `SimpleNamespace`-like object with those attributes and `__call__` (a tiny class in the test file); `FRAME` a 4×4 mono `Frame`.

- [ ] **Step 2: Run, expect `ImportError: cannot import name 'Pipeline'`**

Run: `pixi run -e humble pytest src/arm_client/test/test_detection.py -v`

- [ ] **Step 3: Implement `Stage`, `Pipeline` in `detection.py`.** Error messages name the stage by `provides` (`"stage 'b' requires 'x', not provided by an earlier stage"`).

- [ ] **Step 4: Run, all pass.**

- [ ] **Step 5: Commit** `perception: Pipeline of feature-to-feature stages`

---

### Task 3: `ArucoMarkerStage` (markers)

**Files:**
- Create: `src/arm_client/arm_client/perception/markers.py`
- Test: `src/arm_client/test/test_markers.py`

**Interfaces:**
- Consumes: `Stage` protocol (Task 2), `Frame.gray()`.
- Produces:
  - `@dataclass(frozen=True) class Marker: id: int; corners: NDArray` (`(4, 2)` float px, TL, TR, BR, BL).
  - `class ArucoMarkerStage`: `requires = None`, `provides = "markers"`; `__init__(self, dictionary: str = "DICT_APRILTAG_36h11", corner_refinement: str = "subpix")` with `corner_refinement` in `{"none", "subpix", "contour", "apriltag"}` (else `ValueError`), unknown dictionary name → `ValueError`; builds one `cv2.aruco.ArucoDetector` in `__init__`; `__call__(frame, upstream) -> list[Marker]` sorted by id.
- Test helper (in `test_markers.py`, reused by Task 4): `render_tag(marker_id, size, T_cam_tag, intr, image_size=(480, 640)) -> NDArray` mono uint8: draws `generateImageMarker(dict, id, 200)` padded with a 40 px white quiet zone into a mid-grey image by `cv2.getPerspectiveTransform` + `warpPerspective` of the marker's outer corners onto `cv2.projectPoints(marker_object_points(size), T_cam_tag)`; also returns the projected corners `(4, 2)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_detects_rendered_tag_id_and_corners():
    T = pose(t=(0.02, -0.01, 0.40), rpy=(0.3, -0.2, 0.1))
    img, corners = render_tag(7, 0.04, T, INTR)
    (m,) = ArucoMarkerStage()(frame(img), None)
    assert m.id == 7
    np.testing.assert_allclose(m.corners, corners, atol=0.5)

def test_blank_frame_gives_no_markers():
    assert ArucoMarkerStage()(frame(np.full((480, 640), 128, np.uint8)), None) == []

def test_marker_cut_by_image_border_is_not_detected():
    img, _ = render_tag(7, 0.04, pose(t=(0.21, 0.0, 0.40)), INTR)   # centre at x≈635 px: right half outside the 640 px image
    assert ArucoMarkerStage()(frame(img), None) == []

def test_color_frame_and_two_tags_sorted_by_id(): ...   # BGR input, ids 9 and 3 → [3, 9]

def test_bad_dictionary_or_refinement_raises():
    with pytest.raises(ValueError): ArucoMarkerStage(dictionary="DICT_NOPE")
    with pytest.raises(ValueError): ArucoMarkerStage(corner_refinement="best")
```

`pose(t, rpy)` builds a 4×4 with `scipy.spatial.transform.Rotation` if present in the env, else `cv2.Rodrigues`; `frame(img)` wraps in `Frame(img, INTR, stamp=0.0, received=0.0)`.

- [ ] **Step 2: Run, expect `ModuleNotFoundError: arm_client.perception.markers`**

Run: `pixi run -e humble pytest src/arm_client/test/test_markers.py -v`

- [ ] **Step 3: Implement `Marker`, `marker_object_points(size: float) -> NDArray` (`(4, 3)`, Global Constraints order), `ArucoMarkerStage` in `markers.py`.** `corners` from `detectMarkers` come as `(1, 4, 2)` per marker: reshape to `(4, 2)`.

- [ ] **Step 4: Run, all pass.** If the corner tolerance fails only with `"none"` refinement, the test uses the default `"subpix"`, keep 0.5 px.

- [ ] **Step 5: Commit** `perception: AprilTag 36h11 marker stage (cv2.aruco)`

---

### Task 4: `MarkerPoseStage` (marker_poses)

**Files:**
- Modify: `src/arm_client/arm_client/perception/markers.py`
- Test: `src/arm_client/test/test_markers.py`

**Interfaces:**
- Consumes: `Marker`, `marker_object_points`, `render_tag` (Task 3); `Frame.intrinsics.K`, `.dist`.
- Produces:
  - `@dataclass(frozen=True) class MarkerPose: id: int; T_cam_marker: NDArray` (4×4); `size: float`; `error: float` (RMS reprojection error of the chosen solution [px]); `ambiguity: float` (chosen error / other solution's error, in [0, 1]; ~1 = ambiguous).
  - `class MarkerPoseStage`: `requires = "markers"`, `provides = "marker_poses"`; `__init__(self, marker_size: float | None = None, sizes: dict[int, float] | None = None)`; `__call__(frame, markers: list[Marker]) -> list[MarkerPose]`, same order as the markers, skipping ids with no size.

- [ ] **Step 1: Write the failing tests**

```python
def test_pose_of_rendered_tag_matches_truth():
    T = pose(t=(0.02, -0.01, 0.40), rpy=(0.5, -0.3, 0.2))
    img, _ = render_tag(7, 0.04, T, INTR)
    out = Pipeline([ArucoMarkerStage(), MarkerPoseStage(marker_size=0.04)])(frame(img))
    (p,) = out["marker_poses"]
    np.testing.assert_allclose(p.T_cam_marker[:3, 3], T[:3, 3], atol=2e-3)       # 2 mm at 40 cm
    assert rotation_angle(p.T_cam_marker[:3, :3].T @ T[:3, :3]) < np.deg2rad(2)
    assert p.error < 0.5 and p.ambiguity < 0.5

def test_pose_from_exact_corners_is_exact():           # no rendering: projected corners in, pose out
    T = pose(t=(0.0, 0.05, 0.6), rpy=(0.4, 0.1, 0.0))
    corners = project(marker_object_points(0.03), T, INTR)
    (p,) = MarkerPoseStage(marker_size=0.03)(frame(BLANK), [Marker(1, corners)])
    np.testing.assert_allclose(p.T_cam_marker, T, atol=1e-6)

def test_pose_uses_per_id_size_and_skips_unknown_size():
    ...  # sizes={1: 0.06}, marker_size=None, markers ids 1 and 2 → one pose, id 1, distance scaled by 0.06

def test_frontal_marker_reports_ambiguity():
    T = pose(t=(0.0, 0.0, 0.8), rpy=(0.0, 0.0, 0.0))   # facing the camera, ~22 px wide: still detected, pose ambiguous
    img, _ = render_tag(7, 0.03, T, INTR)
    out = Pipeline([ArucoMarkerStage(), MarkerPoseStage(marker_size=0.03)])(frame(img))
    assert out["marker_poses"][0].ambiguity > 0.5

def test_distortion_coefficients_are_used(): ...  # INTR with dist=(0.1, -0.05, 0, 0, 0): exact-corner test still exact
```

`project(points, T, intr)` = `cv2.projectPoints` with `cv2.Rodrigues(T[:3,:3])`; `rotation_angle(R) = arccos(clip((trace(R) - 1) / 2, -1, 1))`.

- [ ] **Step 2: Run, expect `ImportError: cannot import name 'MarkerPoseStage'`**

- [ ] **Step 3: Implement `MarkerPose`, `MarkerPoseStage`.** `cv2.solvePnPGeneric(obj, corners, K, dist or None, flags=cv2.SOLVEPNP_IPPE_SQUARE)` returns 2 solutions sorted by `reprojectionError`; keep the first, `ambiguity = err[0] / err[1]` (1.0 if `err[1] == 0`, 0.0 if only one solution). `__init__` raises `ValueError` if neither `marker_size` nor `sizes` is given or any size ≤ 0.

- [ ] **Step 4: Run, all pass.** If `test_frontal_marker_reports_ambiguity` sits near 0.5, tune the case (farther / smaller tag) rather than the threshold, and note the measured value in the test.

- [ ] **Step 5: Commit** `perception: marker pose stage (IPPE square, ambiguity)`

---

### Task 5: Factory and default config

**Files:**
- Modify: `src/arm_client/arm_client/perception/detection.py`
- Create: `configs/perception/detector.yaml`
- Modify: `src/arm_client/arm_client/perception/__init__.py`
- Test: `src/arm_client/test/test_detection.py`

**Interfaces:**
- Consumes: `Pipeline` (Task 2), `ArucoMarkerStage`, `MarkerPoseStage` (Tasks 3–4).
- Produces: `STAGES: dict[str, type]` = `{"aruco_markers": ArucoMarkerStage, "marker_poses": MarkerPoseStage}` (in `detection.py`, imported lazily inside `make_detector` to avoid a `detection` ↔ `markers` import cycle); `default_detector_path() -> Path` (`CONFIG_DIR / "perception" / "detector.yaml"`); `make_detector(path: str | Path | None = None) -> Pipeline`; `detector_from_dict(data: dict) -> Pipeline`. YAML shape: top-level key `stages:` only, a list of mappings with `type:` plus that stage's constructor arguments.

`configs/perception/detector.yaml`:

```yaml
# Detector pipeline for arm_client.perception (DETECTOR_PLAN.md); stages run top to bottom,
# each reads the feature the one before provides. `type` picks the stage, other keys are its arguments.
stages:
  - type: aruco_markers          # → markers
    dictionary: DICT_APRILTAG_36h11
    corner_refinement: subpix    # none | subpix | contour | apriltag (+2 ms, more accurate)
  - type: marker_poses           # markers → marker_poses (T_cam_marker)
    marker_size: null            # [m] black square edge, for ids not in `sizes`; measure the printed tag
    sizes: {}                    # {id: size [m]}
```

- [ ] **Step 1: Write the failing tests**

```python
def test_repo_detector_config_builds_markers_then_poses():
    with pytest.raises(ValueError, match="marker_size"):   # repo default has no size until a tag is measured
        make_detector()
    det = detector_from_dict({"stages": [{"type": "aruco_markers"}, {"type": "marker_poses", "marker_size": 0.04}]})
    assert [s.provides for s in det.stages] == ["markers", "marker_poses"]

def test_make_detector_rejects_bad_order_and_unknown_keys():
    with pytest.raises(ValueError, match="marker_poses"):
        detector_from_dict({"stages": [{"type": "marker_poses", "marker_size": 0.04}]})
    with pytest.raises(ValueError, match="nope"):
        detector_from_dict({"stages": [{"type": "nope"}]})
    with pytest.raises(ValueError, match="threshold"):
        detector_from_dict({"stages": [{"type": "aruco_markers", "threshold": 3}]})
    with pytest.raises(ValueError, match="stages"):
        detector_from_dict({"stage": []})

def test_pipeline_on_blank_frame_returns_empty_features():
    det = detector_from_dict({"stages": [{"type": "aruco_markers"}, {"type": "marker_poses", "marker_size": 0.04}]})
    with Camera(BlankSource(), detector=det) as camera:   # test stub: FrameSource whose read() sleeps 10 ms, returns a mid-grey 480×640 Frame
                                                        # (pytest.ini uses --import-mode=importlib: test_perception's FakeSource is not importable)
        s = camera.wait_until_ready(timeout=2.0)
    assert s.result == {"markers": [], "marker_poses": []}
    assert camera.stats().errors == 0
```

- [ ] **Step 2: Run, expect `ImportError: cannot import name 'make_detector'`**

- [ ] **Step 3: Implement.** Unknown stage arguments: catch the constructor's `TypeError` and re-raise `ValueError(f"stage {i} ({type}): {e}")`; unknown top-level keys → `ValueError`. Export `Pipeline`, `Stage`, `make_detector`, `Marker`, `MarkerPose`, `ArucoMarkerStage`, `MarkerPoseStage` from `__init__.py`; update its module docstring with one line for the detectors.

- [ ] **Step 4: Run `test_detection.py`, `test_markers.py`, `test_perception.py`; all pass.**

- [ ] **Step 5: Commit** `perception: make_detector builds the pipeline from detector.yaml`

---

### Task 6: `fr3 camera --detect` preview and docs

**Files:**
- Modify: `src/arm_client/arm_client/perception/markers.py` (`draw_markers`)
- Modify: `src/arm_client/arm_client/cli.py` (`cmd_camera` ~:194, parser ~:322, usage line :15)
- Modify: `CLAUDE.md` (perception row of Key Source Files), `SIM2REAL_PLAN.md` (Perception work item 2: detector done, `BlockTracker` next)
- Test: `src/arm_client/test/test_markers.py`

**Interfaces:**
- Consumes: `make_detector`, `Marker`, `MarkerPose`.
- Produces: `draw_markers(image: NDArray, features: dict[str, Any], intrinsics: Intrinsics) -> NDArray` (a BGR copy: `cv2.aruco.drawDetectedMarkers` for `features["markers"]`, `cv2.drawFrameAxes` at half the marker size for each of `features.get("marker_poses", [])`); `fr3 camera --detect [--detector PATH]`.

- [ ] **Step 1: Write the failing test**

```python
def test_draw_markers_draws_on_a_copy():
    img, _ = render_tag(7, 0.04, pose(t=(0, 0, 0.4)), INTR)
    det = Pipeline([ArucoMarkerStage(), MarkerPoseStage(marker_size=0.04)])
    out = draw_markers(img, det(frame(img)), INTR)
    assert out.shape == (480, 640, 3) and not np.array_equal(out[..., 0], img)
    assert img.ndim == 2                                      # input untouched
```

- [ ] **Step 2: Run, expect `ImportError: cannot import name 'draw_markers'`**

- [ ] **Step 3: Implement `draw_markers`; in `cmd_camera` build `Camera(make_source(config), detector=make_detector(args.detector) if args.detect else None)` (a `ValueError` from `make_detector` printed as `fr3 camera: ...`, exit 1, like the source errors), draw with `draw_markers` when `sample.result` is set, and print the marker ids with their distance in the `--no-window` mode.** Update the usage line, `CLAUDE.md` perception row (`detector pipeline: configs/perception/detector.yaml`), `SIM2REAL_PLAN.md` item 2.

- [ ] **Step 4: Run all perception tests; pass. Then by hand with the D435f plugged in and a printed 36h11 tag (measure its black square, set `marker_size`):**

Run: `pixi run -e humble fr3 camera --detect`
Expected: the tag outlined with its id and axes; `detect` in the overlay ≲ 5 ms; distance printed matches a ruler to ~1 cm.

- [ ] **Step 5: Commit** `fr3 camera --detect: marker preview`
