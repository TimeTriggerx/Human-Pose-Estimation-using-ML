# Human Pose Estimation using ML

Detect human body keypoints in images and video — OpenPose via OpenCV DNN, plus a MediaPipe variant and a Streamlit demo app.

![Demo](pose-gif.gif)

## What it does

| Script | What it does |
| --- | --- |
| `pose_estimation.py` | Runs pose estimation on `stand.jpg` and saves the skeleton overlay as `OutPut-image.png` |
| `pose_estimation_Video.py` | Runs it frame-by-frame on `run1.mp4` with a live preview (press `q` to quit) |
| `HME_image.py` | MediaPipe Pose on `stand.jpg`, prints all 33 landmarks (x, y, z) |
| `estimation_app.py` | Streamlit app — upload an image or use the demo, adjust the confidence threshold, see original vs estimated pose |

## How it works

The image and video scripts load the OpenPose model (`graph_opt.pb`, included in the repo) with OpenCVs DNN module, detect 18 body parts from heatmaps, and draw the skeleton using the defined pose pairs. Confidence threshold is 0.2. The MediaPipe script uses `mp.solutions.pose` in static image mode.

![Output on a still image](OutPut-image.png)

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` pins `opencv-python-headless`, `streamlit`, `numpy`, `matplotlib` and `Pillow`. `mediapipe` is needed for `HME_image.py` and is not pinned there — install it separately with `pip install mediapipe`.

## Usage

```bash
python pose_estimation.py        # image -> OutPut-image.png
python pose_estimation_Video.py  # video, live preview
python HME_image.py              # MediaPipe landmarks on stand.jpg
streamlit run estimation_app.py  # web demo
```

## Files

- `graph_opt.pb` — OpenPose TensorFlow model (7.8 MB)
- `stand.jpg`, `run.jpg` — sample images; `OutPut-image.png` — sample output
- `pose-gif.gif`, `output.mov`, `run.mov`, `run1.mp4` — demo clips
