# ARK Fresher Selection Task

## Task 2.1: Deep Residual Learning (ResNet)
A short summary of the paper: why very deep plain networks are
harder to train, and how residual (skip) connections help.
- Report: `Task 2.1/`

## Task 2.2: Smart Meter Reading on the Edge
An INT8 YOLO11n locks on to a fixed 7-segment display. The segments
are then read from their brightness, and YOLO runs again only when
the lock is lost.

| File | Contents |
|---|---|
| `Task 2.2/Phase 0.pdf` | CNNs, transfer learning, INT8 quantisation |
| `Task 2.2/Report.pdf` | Architecture document |
| `Task 2.2/training.ipynb` | Training, blocked split, INT8 export |
| `Task 2.2/meter_reader.ipynb` | Lock-on and segment reading |
| `Task 2.2/best_int8.tflite` | Quantised model |

### Results
| Measure | Value |
|---|---|
| Model size, FP32 to INT8 | 10.7 MB to 3.2 MB |
| mAP50-95, FP32 / INT8 | 0.813 / 0.812 |
| Settled readings correct | 198 / 198 |
| Frames that ran YOLO | 14 / 330 |
| Locked frame / YOLO frame | 2.45 ms / 121 ms |

Timings are from a Colab CPU, not a Raspberry Pi. Test frames were
made from 11 pictures with added noise and flicker.

### Running
Open the notebooks in Google Colab. The dataset is not included,
and the Google Drive paths need to be changed to your own.

## Task 2.3: Optical Flow (in progress)
- Lucas-Kanade sparse optical flow from scratch
- Trajectories of the two moving subjects
- Collision point prediction
- Feature matching between two images
