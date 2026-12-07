# CLAUDE.md

## What this is
Hetero Stereo Matching (HSM), RA-L 2023: real-time semi-dense disparity estimation
between a frame camera (DSEC left rectified images, cam1) and an event camera (DSEC
right events, cam3). Events are aligned per depth hypothesis with the camera's 6-DoF
motion ("aligned event images", AEI); the set of hypotheses is reduced with the
Maximum Shift Distance (MSD). Pure Python + pyCUDA (kernels in `HSM/cuda/source.cu`).

## Layout
- `HSM/main.py` — entry: `python main.py <DSEC_dir/> <sequence>` (run from `HSM/`, relative paths `config/`, `cuda/`).
- `HSM/dataloader.py` — DSEC loader; first run converts images + events into `<DSEC_dir>/<seq>_processed_data.hdf5`; GT from `<seq>_disparity_image/*.png` (every 2nd frame).
- `HSM/HSM.py` — pipeline: rectify, gradients, KLT features (`FeatureTracker.py`), event image, init NCC stereo (dI/dt vs events, the "init" baseline), PnP pose, MSD + AEI NCC ("proposed"), metrics (`metric.py`), timing mode.
- `HSM/config/config.yaml` — feature num, disparity range (100), NCC kernel radius, msd_gap, `time_estimation` (runs every kernel 10x), visualisation flags.

## Build / run (Docker)
- `Dockerfile` (root): `nvidia/cuda:11.8.0-devel-ubuntu20.04`, Python 3.8, pycuda 2022.2.2, opencv-headless.
- `docker/fetch_dsec_subset.py <dir> <seq> <N>` — downloads DSEC calibration/timestamps/GT/right events, the first N left images by range requests, truncates timestamps and events.h5 to the window.
- `docker/run_hsm.py` — headless copy of main.py loop: sorts glob results (upstream relies on directory order), replaces cv2.imshow by PNG dumps, prints metrics and `[demo] RESULT: PASS|FAIL`.
- `docker/run_demo.sh` — default CMD.
See the Dockerfile header for the exact commands. GPU is required (no CPU path).

## Docker (replication)

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/haram-kim__hetero_stereo_matching:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/haram-kim__hetero_stereo_matching:demo osrr/haram-kim__hetero_stereo_matching:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).
