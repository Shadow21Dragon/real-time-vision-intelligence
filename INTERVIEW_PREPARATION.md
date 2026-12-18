# Interview Preparation — Real-Time Vision Intelligence

## Two-minute explanation
"I built a real-time object detection and counting system. A YOLO detector
finds objects per frame, then my own multi-object tracker gives each object a
persistent ID using a constant-velocity Kalman filter for motion prediction
and Hungarian assignment on IoU to match detections to tracks. Counting means
unique track IDs per class — not per-frame detections — so a person standing
in frame for five minutes counts once. The pipeline is detector-agnostic: the
same tracking/counting code runs on webcam, video files, or scripted
detections in unit tests, which is how identity persistence through motion and
occlusion is verified without a GPU. I benchmarked it on CPU: detection is
~123 ms of a ~124 ms frame budget, tracking adds ~1.2 ms — so the engineering
lever is the detector (model size, resolution, ONNX/TensorRT, GPU), not the
tracker. Everything is configured via YAML/CLI, exports tracked detections to
CSV, and ships with Docker and CI."

## Resume-ready description
- Built real-time YOLO + OpenCV detection/tracking/counting system (webcam,
  video, image) with a from-scratch SORT-style tracker: constant-velocity
  Kalman filter + class-aware Hungarian IoU association, occlusion coasting
  via `max_age`, and unique-object counting per class.
- Implemented class-aware Non-Maximum Suppression, confidence/class filtering,
  per-frame CSV export of track IDs/boxes, and latency measurement (mean/p95/
  EMA FPS); benchmarked CPU inference showing tracking overhead of ~1% vs detection.
- Modular `src/` package with detector protocol (Ultralytics YOLO, scripted
  fake for tests), YAML+CLI configuration with validation, structured logging,
  20 passing pytest tests, ruff lint/format, Dockerfile + GitHub Actions CI.

**Skills demonstrated:** YOLO/Ultralytics, OpenCV, multi-object tracking
(Kalman filter, Hungarian algorithm, IoU), NMS, NumPy, SciPy, Python packaging
(pyproject), pytest, Docker, GitHub Actions, benchmarking methodology.

## Architecture & design decisions
Frame source → YOLO detector → confidence/class filter → class-aware NMS →
Kalman-predict + Hungarian-match tracker → annotate/HUD + CSV + unique counts.
Key decisions: (1) Detector is a Protocol — tests inject scripted detections,
so tracking logic is verified deterministically without torch/webcam.
(2) SORT over DeepSORT/ByteTrack: no appearance model to train/download; motion
+ IoU matched sophisticated trackers on MOT when the detector is strong, and
every line is implementable/defensible. (3) `ultralytics` imported lazily —
core package and CI run without the ~2 GB torch install. (4) Counting = unique
track IDs ever created per class. (5) Display is optional/isolated from `run()`
so headless tests never need a GUI.

## Algorithms & math foundations
- **IoU** = |A∩B| / |A∪B| for axis-aligned boxes; 0 disjoint, 1 identical.
- **NMS**: sort by confidence desc; greedily keep a box, suppress same-class
  boxes with IoU > threshold. O(n²) worst case, fine at detection counts.
- **Kalman filter**: state [cx, cy, w, h, vx, vy, vw, vh]; predict
  x←Fx, P←FPFᵀ+Q; update with gain K = PHᵀ(HPHᵀ+R)⁻¹ blending prediction with
  measurement. Q = process noise (how much we distrust constant velocity),
  R = measurement noise (how much we distrust detector boxes). Velocity is
  learned, not assumed.
- **Hungarian (scipy `linear_sum_assignment`)**: globally optimal one-to-one
  assignment minimising total cost (1−IoU), gated by class and an IoU floor.
  Greedy fallback exists if SciPy is absent.
- **Latency stats**: EMA (α=0.1) for a stable HUD number, mean + p95 over a
  120-frame window for reporting.

## Model selection reasoning
Default `yolov8n.pt`: smallest YOLOv8, 80 COCO classes, ~6 MB weights,
fastest CPU/GPU throughput; `--model yolov8s/m/l/x.pt` trades latency for
accuracy with no code change. Confidence 0.25 and NMS IoU 0.45 are Ultralytics/
COCO-standard operating points — starting points to tune per domain, not
universal truths. Verified on `bus.jpg`: 1 bus + 4 people found (the known
content), plus one honest 0.26-confidence false-positive stop sign.

## Bottlenecks & trade-offs
Measured: detection 123.1 ms vs NMS+tracking 1.2 ms (99%/1%) on CPU at
1080p-class input. So: model size ↑ → accuracy ↑, FPS ↓↓; input resolution ↑
→ small-object recall ↑, cost ↑ quadratically-ish; confidence ↑ → precision ↑,
recall ↓. Motion-only tracking fails on long occlusion/crossing identical
objects (no ReID) — accepted for explainability, ByteTrack is the upgrade.
Python loop + array copies in drawing are fine at this scale; a streaming
service (RTSP, batching, async capture) is out of scope and stated as such.

## Common bugs solved
- Counting per-frame detections (300 frames = "300 people") → unique track IDs.
- ID switches from frame-to-frame matching without prediction → Kalman predict
  before matching, so association compares *where the object should be*.
- Tracks dying instantly on a missed detection → coast on prediction for
  `max_age` frames, then delete (tested both paths).
- Cross-class suppression (person box killing bicycle box) → class-aware NMS
  and class-gated association.
- Trailing-sliver chunks/tracks double-spawning → matched-gating + min IoU floor.
- GUI calls breaking headless runs → display isolated behind `--show`.

## 30 technical questions (with answers)
1. **Detection vs tracking?** Detection: boxes in one frame, no identity.
   Tracking links detections over time with persistent IDs despite motion/
   occlusion — required for counting unique objects.
2. **Why YOLO (one-stage) over R-CNN (two-stage)?** Real-time: single forward
   pass predicts boxes+classes; two-stage is more accurate historically but
   far slower. For real-time constraints, one-stage wins.
3. **What does NMS do and why?** Detectors fire multiple overlapping boxes per
   object; NMS keeps the highest-confidence box and suppresses others with
   IoU > threshold. Without it you'd draw/count duplicates.
4. **Class-aware vs agnostic NMS?** Class-aware suppresses only same-class
   overlaps — a person riding a bicycle stays two boxes. Agnostic can delete
   one legitimately overlapping object of another class.
5. **Confidence threshold trade-off?** Higher → fewer false positives, more
   misses. It's an operating point on the precision/recall curve, tuned per use.
6. **IoU definition/limits?** Intersection/union of boxes. Blind to *which*
   pixels overlap and sensitive to small-box jitter — hence thresholds ~0.3–0.5
   for matching, not 0.9.
7. **Kalman filter in one line?** Recursive Bayes-optimal estimate for linear/
   Gaussian systems: predict with motion model, correct with measurement
   weighted by relative uncertainties (Q vs R).
8. **Why constant-velocity?** Objects mostly move smoothly frame-to-frame;
   SORT showed it's enough with a strong detector, and it's 8-dim — cheap.
9. **What is F, H, Q, R in your tracker?** F: state transition (pos += vel).
   H: observation matrix (first 4 state dims = measured cx,cy,w,h).
   Q: process noise covariance. R: measurement noise covariance.
10. **Hungarian vs greedy association?** Hungarian gives the globally minimum
    total-cost one-to-one matching; greedy can steal a detection another
    track needs. Cost here = 1−IoU, class-gated.
11. **What happens during occlusion?** Track coasts on Kalman prediction up to
    `max_age` frames (default 30 ≈ 1 s); if a detection re-associates, same ID
    resumes; else track ends and a reappearance is a new object.
12. **How is counting computed?** Unique track IDs created per class over the
    run. Per-frame active count is reported separately in the HUD.
13. **Why is your tracker ~1 ms while detection is ~123 ms?** Tracker is a few
    8×8 matrix ops + assignment over ≤ tens of objects; detector is a CNN
    forward pass over ~1 MP. Measured, not assumed (benchmark script).
14. **How would you speed up CPU inference?** Smaller model (n→s is wrong way;
    stay at n), reduce input resolution, export ONNX/TensorRT, INT8/FP16,
    frame skipping, or GPU. Detection dominates, so optimise detection.
15. **Anchor-based vs anchor-free (YOLOv8)?** v8 is anchor-free: predicts box
    centres/extents directly per grid location, removing anchor-matching
    hyperparameters — simpler training, competitive accuracy.
16. **Loss functions in YOLO?** Box regression (CIoU-style), objectness/class
    BCE (v8: decoupled head, Varifocal-style classification loss). Know CIoU
    penalises centre distance + aspect ratio beyond plain IoU.
17. **Precision/recall/mAP?** P=TP/(TP+FP), R=TP/(TP+FN); AP = area under the
    precision-recall curve per class; mAP averages over classes (and IoU
    thresholds for mAP@[.5:.95]). Checkpoint selection uses mAP, not accuracy.
18. **Why can't classification "accuracy" evaluate a detector?** No single
    label per image; errors are localisation + duplicate + miss + false-alarm
    types, captured by precision/recall at IoU thresholds.
19. **Data leakage in video evaluation?** Adjacent frames are near-duplicates —
    split by video/scene, never random frames, or metrics are inflated.
20. **How do you test tracking without a model?** ScriptedDetector returns
    known moving boxes; tests assert ID persistence, velocity learning,
    occlusion coasting/expiry, class gating. Deterministic, runs in CI.
21. **ID switch causes?** Crossing objects with similar predicted positions,
    long occlusion beyond max_age, detector misses/false positives, class flip.
22. **Track fragmentation?** One object → many short tracks (ID churn inflates
    counts). Mitigations: max_age coasting, min_hits confirmation, better detector.
23. **False positives counted?** A spurious detection spawns a track and counts.
    Mitigations: confidence floor, min_hits≥2–3 before counting, temporal filtering.
24. **CPU vs GPU deployment differences?** Device string (`""`=auto, `cpu`, `0`);
    batching helps GPU throughput; latency (single-frame) vs throughput differ.
25. **FP16/INT8 trade-offs?** Speed/memory up, small accuracy drop; INT8 needs
    calibration data. Measure mAP after quantisation, don't assume.
26. **What is the receptive field / why does resolution matter for small objects?**
    Small objects occupy few feature-map cells at deep strides; higher input
    resolution preserves them at quadratic compute cost.
27. **How does `--show` differ headless?** OpenCV imshow needs a display;
    pipeline separates frame processing from display/writing so Docker/CI use
    file I/O. Webcam requires a local desktop/camera device.
28. **Config precedence?** Defaults ← YAML file ← CLI overrides, validated
    (ranges checked, unknown keys rejected) — misconfiguration fails fast.
29. **How do you keep secrets/weights out of git?** `.gitignore` covers `*.pt`,
    outputs, `.env`; weights download on first run (Ultralytics AGPL terms noted).
30. **Production next steps?** Streaming server (RTSP/WebRTC), async capture/
    inference threads, ONNX/TensorRT export, ByteTrack/ReID, line-crossing
    counts, alerting, model/version registry + drift monitoring.

## 10 challenging follow-ups
1. **Your counter double-counts someone who leaves and re-enters after 60 frames — fix?**
   Appearance ReID embeddings + re-identification gallery with a time-window
   policy; or accept "visits" vs "unique people" semantics and document it (current choice).
2. **Two people cross and IDs swap — why, and how would ByteTrack help?**
   Predictions overlap; IoU association is ambiguous. ByteTrack adds a second
   association round for low-confidence detections, keeping tracks alive through
   detector misses instead of terminating them.
3. **Detector misses a person for 2 seconds (crowd occlusion)?** max_age=30@30fps
   expires the track → new count on reappearance. Raise max_age (stale-track
   risk) or add ReID — a policy trade-off, measurable via IDF1-style metrics.
4. **Prove tracking overhead is really 1%?** Benchmark splits stages with timers
   around detect vs NMS+track (script output); warmup excluded; same hardware.
   Scaling: assignment is O(n³) Hungarian but n is detections/track count (small).
5. **Camera moves (PTZ/drone)?** Constant-velocity in image coords breaks;
   need camera-motion compensation (feature homography) before Kalman predict.
6. **Night/rain degradation?** Detector domain shift: confidence drops, boxes
   jitter → R should rise (trust measurements less), retrain/fine-tune on domain
   data, IR/thermal models. Monitoring: track-length & confidence distributions.
7. **Counting accuracy metric?** Compare unique-count vs ground-truth counts per
   sequence (MAE/ratio), plus tracking metrics (MOTA/IDF1) — count alone hides ID swaps.
8. **Latency p95 vs mean?** p95 exposes jitter (GC, thermal throttle, I/O stalls)
   that mean hides; real-time systems budget on tail latency.
9. **Why not just use Ultralytics' built-in tracker?** Built-ins are fine in
   production, but implementing SORT forces understanding of prediction/
   association/failure modes — and the protocol lets me swap it in later.
10. **Edge device (Jetson/RPi) plan?** Nano model → ONNX/TensorRT FP16, resize
    input, cap FPS by frame-skip, measure watts/frame; expect single-digit FPS
    on Pi-class CPUs — set stakeholder expectations with the benchmark harness.

## Study checklist
Kalman derivations (predict/update, Q/R tuning) · Hungarian algorithm · CIoU/GIoU
losses · mAP computation · SORT→DeepSORT→ByteTrack evolution · ONNX/TensorRT
export · camera-motion compensation · MOT metrics (MOTA, IDF1, HOTA).
