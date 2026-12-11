# Model card: ResQ Sense person detector

## Model
- **Weights:** Ultralytics YOLOv8n, COCO-pretrained, used as is (not fine-tuned). Only class 0
  (person) is kept.
- **Input:** BGR image or video frame, resized to 640 px (configurable).
- **Optional inference modes:** tiled (sliced) inference for small people; ByteTrack /
  BoT-SORT or IoU tracking across frames.
- **Licence:** YOLOv8 weights and the Ultralytics library are AGPL-3.0; so is this project.

## Intended use
- Help a human operator find people in search-and-rescue imagery (drone, CCTV, handheld).
- Rank what to look at first by a posture heuristic.
- Every output must be checked by a person before it informs a rescue decision.

## Not intended for
- Medical triage. The priority label comes from bounding-box width ÷ height only.
- Identifying people. Track IDs are temporary labels; saved crops are face-blurred by default.
- Fully automatic decisions, or any use without a human in the loop.

## Posture heuristic
| Width ÷ height | Label | Priority |
|---|---|---|
| ≥ 1.20 | Lying / Horizontal | CRITICAL |
| ≥ 0.75 | Crouched / Partial | WARNING |
| < 0.75 | Standing / Vertical | AMBULATORY |

A person seen from above or at an angle, or partly hidden, can get the wrong label.

## Evaluation
**Not yet evaluated on disaster or search-and-rescue data.** No precision, recall or mAP figures
exist for this use. The only measured behaviour so far, on one aerial crowd photo of about 100
people (`tests/test_image.jpg`, 520×384):

| Mode | People found | CPU latency |
|---|---|---|
| Plain, 640 px | 1 | 38 ms |
| Tiled, 256 px tiles | 45 | 347 ms |

Planned: precision / recall on a public SAR dataset (e.g. HERIDAL, SARD), then fine-tuning.

## Known failure modes
- Small or distant people are missed without tiling.
- Partly buried or occluded people produce low confidence or no box.
- False-colour views only recolour brightness; they add no thermal information.
- Low light and smoke reduce recall; CLAHE helps only in moderate darkness.

## Data handling
- Crops of detected people are saved for the incident log. Default privacy mode blurs faces;
  if the face model cannot be loaded, the whole crop is pixelated.
- Incidents and crops older than `RESQ_RETENTION_DAYS` (default 30) are deleted on API start
  or with `resq purge`.
