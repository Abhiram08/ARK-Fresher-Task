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
| `Task 2.2/outputs/` | Training curves and segment spot images |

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

## Task 2.3: Optical Flow from Scratch
Pyramidal Lucas-Kanade written from scratch, then used to remove
camera motion, track two runners, predict their collision and
compare two frames with ORB feature matching.

| File | Contents |
|---|---|
| `Task 2.3/task2.3.py` | All the code |
| `Task 2.3/Task 2.3.pdf` | Report |
| `Task 2.3/flow.mp4` | Optical flow video |
| `Task 2.3/flow_frame.png` | One frame with flow arrows |
| `Task 2.3/left_runner.png`, `right_runner.png` | Trajectory of each runner |
| `Task 2.3/collision.png` | Predicted collision point |
| `Task 2.3/matching.png` | Feature matches, frames 188 and 212 |

### Results
| Measure | Value |
|---|---|
| Points passing forward-backward check (first pair) | 79 / 100 |
| Predicted / real collision frame | 237 / about 232 |
| Matches: tried, ratio test, RANSAC | 979, 245, 219 |
| Zoom between frames 188 and 212 | 1.35 |

### Running
Put the task video next to `task2.3.py` as `video.mp4`, then run
`python task2.3.py`. Needs OpenCV, NumPy and Matplotlib.

## Tools used
- Python, Google Colab, Google Drive
- Ultralytics YOLO11, LiteRT (TensorFlow Lite)
- OpenCV, NumPy, Matplotlib
- LaTeX for the reports
- Claude (AI assistant): help with writing and understanding the
  code
