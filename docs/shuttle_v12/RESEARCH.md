# Shuttle tracking: public work relevant to RallyIQ v12

Researched 2026-11-28. Read-only desk research; nothing downloaded or installed.

Our problems:
- **P1**: Shuttles from the neighbouring court get tracked between our rallies.
- **P2**: White shuttles are missed against white walls and window light.
- **P3**: A detector that scores better per frame loses end to end, because the tracker is tuned to the old detector's score distribution.

"Unverified" means I could not see the item in a primary source. Licences that a repo does not state are reported as *unstated*. Treat those as "no rights granted" until checked.

---

## 1. Detectors and trackers

### TrackNetV3 (qaz812345), MMAsia 2023
- Links: https://github.com/qaz812345/TrackNetV3 · paper https://people.cs.nycu.edu.tw/~yushuen/data/TrackNetV3.pdf (DOI 10.1145/3595916.3626370)
- **Licence**: the README says the project, "including code and pretrained checkpoints", is MIT. The training data is the TrackNetV2 shuttle dataset, whose licence is unstated (section 3).
- **Weights**: yes. Google Drive `TrackNetV3_ckpts.zip` holds `TrackNet_best.pt` and `InpaintNet_best.pt`: https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA
- **Input**: the tracking module takes `seq_len=8` frames with the median background concatenated (`--bg_mode concat`), at the TrackNet 288x512 resolution. The median is computed per match, or per rally as a fallback. Training uses mixup augmentation. The rectification module ("InpaintNet") takes 16-step sequences of (x, y, visibility) plus a mask, trained with `mask_ratio 0.3`.
- **Metrics** (TrackNetV2 test split):

  | Model | Acc | P | R | F1 |
  |---|---|---|---|---|
  | TrackNetV3 | 97.51 | 97.79 | 99.33 | 98.56 |
  | TrackNetV2 | 94.98 | 99.64 | 94.56 | 97.03 |

- **Fit**: our detector is already "TrackNetV2-era + background median". It is essentially a 3-frame TrackNetV3.
  - The **InpaintNet** idea is the most transferable piece. It is a small sequence model over coordinates that fills gaps and smooths tracks, and it is cheap to train on MPS.
  - The other piece is the **mixup** augmentation. Paste-in shuttle crops onto bright backgrounds would directly target P2.
  - A ready MIT checkpoint makes a good second teacher or ensemble member for pseudo-labelling.

### TrackNetV4 (Raj, Wang, Gedeon), ICASSP 2025
- Links: https://arxiv.org/abs/2409.14543 · https://tracknetv4.github.io · https://github.com/TrackNetV4/TrackNetV4
- **Licence**: code is MIT. The `docs/RESULT.md` download links are all `#` placeholders, so **no usable weights were found**. Their new multi-ball dataset is under a **Research-Only Data Use Agreement**: request form, no commercial use, no sharing.
- **Input**: TensorFlow/Keras. Three-frame sliding window at 288x512. Absolute frame differences go through a learnable "motion prompt" layer. The resulting motion attention map is fused with the decoder features (fusion types A and B).
- **Metrics**: badminton F1 goes from 96.8 (TrackNetV3, 3-in-3-out) to 97.1 with the motion module. Precision is 99.2 and recall 95.1. TrackNetV2 + motion: F1 87.7 to 87.8. The gains are small.
- **Relevance**: the multi-ball dataset explicitly includes multiple courts in one video, multiple balls, and camouflaged balls, and is labelled with the primary ball. That is exactly P1 and P2, but the data cannot be used commercially.
  - The method itself (a frame-difference attention branch) is about 10 lines to add to our PyTorch model. It should help P2: a white shuttle on a white wall still has a temporal difference signal when appearance contrast is near zero.

### TrackNetV5: two different papers share the name
- **(a) Tang et al.**, arXiv 2512.02789 (Dec 2025, v4 Jan 2026): https://arxiv.org/abs/2512.02789
  - Motion Direction Decoupling splits frame differences into signed polarity fields, so the network knows which way motion went.
  - A Transformer "Residual-Driven Spatio-Temporal Refinement" head recovers occluded shuttles.
  - TrackNetV2 dataset: F1 0.9859, accuracy 0.9733, with +3.7% FLOPs over V4.
  - No code or weights were found. Licence n/a.
- **(b) Chang, Wang, Huang** (NYCU, the TrackNetV3 group): https://people.cs.nycu.edu.tw/~yushuen/data/TracknetV5_26.pdf
  - A spatiotemporal U-Net with R(2+1)D blocks and a gated residual motion prompt.
  - TrackNetV5-Lite (width 0.5) has **2.58M parameters** and F1 98.06.
  - Code and weights: unverified (I could not extract the PDF text).
  - A light, motion-aware shuttle-specific model is a realistic target for Mac training.

### WASB-SBDT (NTT, BMVC 2023): "Widely Applicable Strong Baseline"
- Links: https://github.com/nttcom/WASB-SBDT · https://arxiv.org/abs/2311.05237 · weights in [MODEL_ZOO.md](https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md)
- **Licence**: code is MIT. Weights have no separate licence on the repo, so assume the repo licence plus the training-data terms. The badminton weights are trained on the TrackNetV2 dataset (licence unstated).
- **Weights**: yes, Google Drive. **Badminton** weights exist for WASB and for the re-implemented DeepBall, DeepBall-Large, BallSeg, TrackNetV2, ResTrackNetV2 and MonoTrack.
- **Input**: HRNet backbone, 3 frames concatenated at 288x512, no background. Position-aware training targets. Step 1 predicts every frame and step 3 predicts every third frame.
- **Online tracker** (paper section 3):
  - Blob confidence is the sum of heat inside a blob, and position is the heat-weighted centroid.
  - Candidates far from a constant-velocity prediction are rejected, then the most confident remaining candidate is taken.
  - No Kalman or particle filter.
- **Metrics** (TrackNetV2 badminton test set, tau = 4 px):

  | Model | F1 | Acc | AP |
  |---|---|---|---|
  | WASB, step 1 | **93.1** | 89.0 | 91.6 |
  | WASB, step 3 | 91.6 | 87.0 | 88.5 |
  | MonoTrack | 90.9 | 85.9 | 84.9 |
  | TrackNetV2 | 90.5 | 85.6 | 83.6 |

  This is a stricter metric than TrackNetV3's, so the numbers are not comparable with section 1's table.
- **Fit**: the most robust PyTorch baseline with ready badminton weights, and a direct candidate to swap in or ensemble.
  - Its tracker shows the opposite of our P3 problem: the tracker consumes only blob *sum* plus geometry, so it is less sensitive to the score scale than a fixed 0.3 peak threshold.
  - Repo is "tested with CUDA". HRNet runs on MPS, but expect slower training than U-Net.

### BlurBall (Gossard et al., Tübingen), CVPRW 2026 (CVsports)
- Links: https://arxiv.org/abs/2509.18387 · https://cogsys-tuebingen.github.io/blurball · https://github.com/cogsys-tuebingen/BlurBall
- **Licence**: code is MIT. No licence is stated for the weights or the dataset; the website itself is CC BY-SA 4.0. The paper describes the data as from Creative Commons online videos (unverified per clip).
- **Weights**: yes, on a Nextcloud share covering BlurBall plus re-implemented WASB, TrackNetV2, ResTrackNetV2, BallSeg, DeepBall and MonoTrack. All are **table tennis**.
  - Dataset: 64k table-tennis frames labelled with position plus blur length and orientation.
- **Idea**: label the ball at the **centre of its blur streak** rather than the leading edge, and regress blur orientation and length. Built on HRNet with SE attention.
  - Reported (secondary source): F1 about 96.5, blur-length MAE 1.5 px.
  - The inference script de-duplicates repeated frames from re-encoded video, which is relevant to DJI and phone files with duplicate frames.
- **Fit**: a labelling-convention lesson.
  - If our labels mix leading-edge and centre conventions, the peak-score distribution smears and the tracker's thresholds break (P3).
  - Blur direction is also a free velocity cue for the tracker gate, which helps P1: a neighbour shuttle moving away along the other court's axis has the wrong direction.

### TOTNet (Xu et al., Deakin), CVIU 2025
- Links: https://arxiv.org/abs/2508.09650 · https://github.com/AugustRushG/TOTNet
- **Licence**: code is MIT. The `weights/` folder contents are unclear. Their TTA table-tennis dataset is research-only: signed agreement, no commercial use or redistribution.
- **Input**: 3D-conv network over N frames (3, 5, 7 or 9; default 5) at 288x512. Four visibility levels; the visibility-weighted BCE weights occluded frames.
- **Metrics**: on TTA, RMSE drops from 37.30 to 7.19 px and fully-occluded accuracy rises from 0.63 to 0.80. It also supports a `badminton` dataset choice using the TrackNet data.
- **Fit**: the **occlusion augmentation** is reusable without the model. It masks the ball region in the target frame and keeps the label, forcing temporal reasoning.
  - Apply the same idea with "whiten the ball region": blend the shuttle crop toward local background brightness. This synthesises P2 cases from existing labels.

### MonoTrack (Liu & Wang), CVPRW 2022
- Links: https://arxiv.org/abs/2204.01899 · [CVF PDF](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Liu_MonoTrack_Shuttle_Trajectory_Reconstruction_From_Monocular_Badminton_Video_CVPRW_2022_paper.pdf)
- **Licence**: no official code repo was found. Re-implemented weights (MIT code) are available via WASB (badminton) and BlurBall (table tennis).
- **Method**:
  - Pipeline: court detection, homography, 2D shuttle track, then shot segmentation from hits and player poses.
  - Per-shot 3D fit by nonlinear optimisation of a physical shuttle model (gravity plus quadratic drag) with court constraints.
  - Trained and tested on TrackNetV2 data plus 10k synthetic 3D trajectories.
- **Fit**: the template for **3D plausibility filtering** (P1).
  - Our camera is fixed behind the baseline and we already know our court's homography.
  - Fit the drag model per tracklet. Reject tracklets whose best fit puts start or end points outside our court's volume, whose net crossing is not over our net, or whose residual is high.
  - A neighbouring-court shuttle produces a 2D arc that is only consistent in 3D with a trajectory over the *other* court. This beats a 2D logistic ownership model on exactly the ambiguous overlap region.

### Physics and plausibility filtering (2025-2026)
- **TT4D** (arXiv 2605.01234, table tennis): https://arxiv.org/abs/2605.01234
  - The cleanest published recipe for trajectory filters:
    - (i) 2D reprojection check: reject if the max error exceeds 20% of the court diagonal in pixels.
    - (ii) Event plausibility: valid hit and bounce sequence.
    - (iii) ODE-constrained fit: reject if the max 3D deviation from the fit exceeds 30 cm.
  - Code and data are "on the project site" (nimsi123.github.io/tt4d); release status was unclear in the paper.
- **Monocular Badminton Speed Estimation with Air Drag and Court Geometry** (arXiv 2611.00031): https://arxiv.org/abs/2611.00031
  - Fits a gravity plus drag model to a smartphone shuttle track, with calibration from court lines, using robust nonlinear least squares.
  - A **net-plane constraint** reduced the speed error from 13.3% to 8.6%.
  - Key point for us: **drag deceleration breaks the monocular depth ambiguity** (near-slow versus far-fast). That separates our court from the next court using a single camera.
  - No code found.
- **Real-time smash speed on mobile** (arXiv 2509.05334): simple gates such as a maximum plausible speed of 375 km/h plus a Kalman filter.
- **Where Is The Ball** (arXiv 2506.05763): monocular 3D ball trajectory. It notes that physics-only methods need correct segmentation, which argues for doing ownership on hit-to-hit segments.

### Multi-court and distractor balls
- No published method specifically targets "neighbouring-court shuttle rejection". The closest items:
  - TrackNetV4's multi-ball, multi-court, primary-ball dataset (research-only, as above).
  - The 3D-physics gating above.
  - WASB's nearest-to-prediction gating.
- The practical recipe, synthesised from these:
  1. Run the detector on the full frame.
  2. Form tracklets.
  3. Fit per-tracklet 3D drag trajectories in *our* court coordinates.
  4. Score ownership on 3D features: landing point, net-crossing x, apex height, plausibility residual, and blur direction. This is in addition to the current 2D logistic features.

### Other recent work (2024-2026)
- **RacketVision** (AAAI 2026 oral, arXiv 2511.17045): https://github.com/OrcustD/RacketVision · data at https://huggingface.co/datasets/linfeng302/RacketVision · models at https://huggingface.co/linfeng302/RacketVision-Models
  - Licence: code MIT, and the HF dataset card says **MIT**. However, the source is 942 YouTube broadcasts, so the underlying video rights are not the uploader's to license.
  - Contents: 1,672 clips and 435k frames across badminton, tennis and table tennis, with ball CSVs and racket pose.
  - Ball tracking uses a TrackNetV3-based configuration, with downloadable `BallTrack` checkpoints.
  - A **second, larger and more diverse badminton training source** with frame-level positions. Still broadcast views, not baseline amateur views.
- **One-Shot Badminton Shuttle Detection for Mobile Robots** (arXiv 2603.06691): YOLOv8 shuttle detection on moving cameras, F1 0.86. Detector-style; less relevant to our fixed camera.
- **YO-CSA-T** (arXiv 2501.06472): a YOLO plus attention real-time badminton tracker. Lower accuracy than heatmap methods.

---

## 2. Licence summary

| Item | Code | Weights | Data | Badminton weights downloadable? |
|---|---|---|---|---|
| TrackNetV3 | MIT | MIT (README) | TrackNetV2 set, unstated | Yes (GDrive) |
| TrackNetV4 | MIT | none released (placeholders) | Research-only, no commercial use | No |
| TrackNetV5 (Tang) | not found | not found | – | No |
| TrackNetV5 (NYCU) | unverified | unverified | – | Unknown |
| WASB-SBDT | MIT | unstated (repo MIT) | uses TrackNetV2 set | Yes (GDrive) |
| BlurBall | MIT | unstated | unstated (claimed CC video sources) | No (table tennis only) |
| TOTNet | MIT | unclear | TTA research-only | No |
| MonoTrack | no official code | via WASB | TrackNetV2 + synthetic | Yes (WASB re-implementation) |
| RacketVision | MIT | HF (licence per card) | HF card says MIT; YouTube-sourced | Yes |

---

## 3. Badminton datasets with frame-level shuttle positions

| Dataset | Content | Format | Licence | Notes |
|---|---|---|---|---|
| **TrackNetV2 / "Shuttlecock Trajectory Dataset"** ([hackmd](https://hackmd.io/@TUIK/rJkRW54cU); [SharePoint download](https://nycu1-my.sharepoint.com/:u:/g/personal/tik_m365_nycu_edu_tw/EWisYhAiai9Ju7L-tQp0ykEBZJd9VQkKqsFrjcqqYIDP-g?e=S0AB1Z)) | 26 professional broadcast matches plus 3 amateur matches; about 78k labelled frames plus about 12.6k test frames | 1280x720 at 30 fps; per-rally CSV `Frame,Visibility,X,Y`, PNG frames | **Unstated**; a `readme.docx` inside may hold terms. Broadcast footage is BWF/broadcaster copyright, so treat as research-only. | Almost certainly already in our pretraining lineage |
| **RacketVision (badminton part)** | about 461 badminton games out of 942 YouTube broadcasts (all sports) | per-frame ball CSV plus racket pose | HF card: MIT (video rights questionable) | Most diverse new source; high side views |
| **ShuttleSet / ShuttleSet22** ([CoachAI-Projects](https://github.com/wywyWang/CoachAI-Projects)) | 44 matches, 36,492 strokes | **stroke-level only** (hit frame, landing x/y, player positions, homography) | repo MIT; no dataset licence on the ShuttleSet page | **No per-frame shuttle positions.** Useful only for hit-timing and landing priors. |
| **TrackNetV4 multi-ball** | multi-court, multi-ball, night, camouflage | – | Research-only agreement | Closest to P1 and P2, but not usable commercially |
| **Roboflow Universe shuttlecock sets** (e.g. [project-vzq6c](https://universe.roboflow.com/project-vzq6c/shuttlecock-u7vyl), [shuttlecock-flhld](https://universe.roboflow.com/shuttlecock-flhld/shuttlecock-cqzy3-kc9ip), [deteksi-shuttlecock](https://universe.roboflow.com/deteksi-shuttlecock/detection-nt86d), [shuttle-tracking](https://universe.roboflow.com/card-detection-software/shuttle-tracking-g7sjr)) | single images with bounding boxes, often non-sequential | YOLO, COCO, etc. | Most show **CC BY 4.0** on their page (owner-set; verify per project and version) | No temporal context, so they cannot train a 3-frame model directly. Usable as **shuttle crop sources for copy-paste augmentation** (P2). |

---

## 4. Top 5 ideas ranked by expected value for P1-P3 on an MPS Mac

**1. Make the tracker score-scale-invariant, then calibrate per detector (P3).**
- Cost: low (no GPU). Value: high, and it unblocks every future detector.
- Replace the fixed 0.3 peak threshold and any raw-score features with **per-detector calibrated scores**:
  - Isotonic or Platt calibration of peak score against "is a true shuttle within 4 px", fitted on our labelled frames.
  - Alternatively, **rank and quantile features** within the clip.
  - Then use WASB-style blob features (heat sum and centroid) rather than peak height.
- Re-fit the logistic ownership model and tracker thresholds on the new detector's *calibrated* outputs with a small grid or Optuna search against end-to-end rally metrics.
- Precedent: WASB's tracker uses blob-sum plus motion-gated nearest candidate and is robust across detectors. BlurBall recommends a model-specific threshold (0.7).

**2. 3D drag-physics plausibility and ownership per tracklet (P1).**
- Cost: medium (CPU only: scipy least squares). Value: high.
- We have a fixed camera and a known homography for our court. Lift each hit-to-hit tracklet to 3D with the MonoTrack / arXiv 2611.00031 model (gravity plus quadratic drag), optionally with a net-plane constraint.
- Add TT4D-style rejections:
  - reprojection error;
  - ODE residual;
  - net crossing outside our net segment;
  - landing or launch outside our court rectangle plus margin.
- Feed the 3D features into the ownership logistic model.
- Drag deceleration resolves near-slow versus far-fast, which is exactly what separates our air space from the adjacent court's.

**3. Synthetic hard positives: copy-paste plus "camouflage" augmentation (P2).**
- Cost: medium (data pipeline plus a fine-tune on MPS). Value: high.
- Paste real shuttle crops onto bright wall and window regions in our own videos. Sources: our labels, TrackNetV2 frames, and CC BY 4.0 Roboflow crops with attribution.
- Use mixup as in TrackNetV3. Add TOTNet-style occlusion masking plus a "whiten-toward-background" blend so the network learns temporal cues when contrast vanishes.
- Keep labels at blur-streak centre (BlurBall convention), applied consistently.
- Fine-tune from the current checkpoint at low LR. Pair with idea 1 so the gain survives end to end.

**4. Add a motion branch to the detector (P2, some P1).**
- Cost: medium. Value: medium-high.
- TrackNetV4-style learnable attention from frame differences, or V5-style signed differences, fused into our U-Net decoder. This is a small code change, still 3 frames plus median.
- Shuttles against a white wall still produce difference energy. Reported gains on broadcast data are small (+0.3 F1) because broadcast data is easy; our bright-background failures are where it matters.
- An R(2+1)D "TrackNetV5-Lite" (2.6M params) is an alternative architecture that should train comfortably on a shared MPS device.

**5. Ensemble or teacher with public badminton weights, plus learned trajectory rectification (P2, P3).**
- Cost: low-medium. Value: medium.
- Run **TrackNetV3 (MIT weights)** and **WASB badminton** as offline teachers on our unlabelled hall footage, then pseudo-label frames where they agree with our model to grow the training set.
- Train a TrackNetV3-style **InpaintNet** (tiny 1D sequence model, trains in minutes on MPS) on our own tracks to fill short gaps. This means the tracker is less dependent on every detection crossing a threshold, which softens P3.
- Check WASB/TrackNetV2 dataset terms before any commercial shipping of weights trained on them.

Explicitly not recommended: training on the TrackNetV4 multi-ball or TTA data (licences forbid commercial use), and YOLO-style shuttle detectors (they lose to heatmaps on small, blurred shuttles).
