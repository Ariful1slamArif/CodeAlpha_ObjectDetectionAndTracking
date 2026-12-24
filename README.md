# RoadGuard: wrong-way, counting and congestion monitoring

RoadGuard turns an ordinary road camera or a recorded video into a traffic safety monitor. It detects road users with YOLO26, follows each one with a SORT tracker written from scratch, and raises an alert when a vehicle keeps driving against its lane.

I built this for the **CodeAlpha AI internship**, Task 4: Object Detection and Tracking.

**[Open the live demo](https://roadguard-arif.streamlit.app)**: watch real traffic cameras or check your own road video, with nothing to install. If the app is asleep, press the button on the page and wait a moment.

**[Sign in with Google](#sign-in-with-google)** to check your own video. The live cameras need no account.

![RoadGuard demo](docs/demo.gif)

> The wrong-way alerts in this demo are **simulated**. Everyone in the clip drives correctly. I reversed the legal direction of the middle lane in the config to show what an alert looks like.

## Sign in with Google

[![The sign-in page of RoadGuard](docs/sign-in.png)](https://roadguard-arif.streamlit.app/check-a-video)

| Page | Sign-in needed? |
|---|---|
| **[Check a video](https://roadguard-arif.streamlit.app/check-a-video)**: upload your own road video | **Yes, with a Google account** |
| **[Live cameras](https://roadguard-arif.streamlit.app)**: watch public traffic cameras | No |

1. Open **[Check a video](https://roadguard-arif.streamlit.app/check-a-video)** and press **Sign in with Google**.
2. Choose your Google account. The password goes to Google only, and RoadGuard never sees it.
3. Upload your video. Press **Sign out** at any time.

RoadGuard receives your name, email address and profile picture from Google. It shows your name on the page and saves none of it. More on the [privacy page](https://roadguard-arif.streamlit.app/privacy).

The sign-in uses OpenID Connect through Streamlit's `st.login`. If its settings are missing or wrong, the site shows a clear message instead of an error page. To set it up for your own copy, see [Website](#website).

## The problem

Wrong-way driving and unmanaged congestion are everyday dangers on roads in Dhaka. Many roads have cameras, but nobody can watch every screen all the time. RoadGuard is for a traffic officer or a campus or road-safety team that wants a camera to:

- point out vehicles driving the wrong way, and keep a snapshot as evidence
- count vehicles by type and direction
- show which lane is getting congested

A person should always check an alert before acting on it.

## How it works

```mermaid
flowchart LR
    A[Webcam or video<br>OpenCV] --> B[YOLO26 nano<br>finds road users]
    B --> C[SORT tracker<br>gives each one an ID]
    C --> D[Lane rules]
    L[(Lane config<br>JSON)] --> D
    D --> E[Wrong way]
    D --> F[Counting]
    D --> G[Congestion]
    E & F & G --> H[(SQLite log<br>and snapshots)]
    E & F & G --> I[Live view and<br>Streamlit dashboard]
```

| Part | File | What it does |
|---|---|---|
| Detector | [`roadguard/detector.py`](roadguard/detector.py) | YOLO26 nano, COCO pre-trained. Keeps person, bicycle, car, motorcycle, bus and truck. Uses the GPU if PyTorch finds one. |
| Tracker | [`roadguard/sort_tracker.py`](roadguard/sort_tracker.py) | My own SORT: Kalman filter, IoU and Hungarian matching with numpy and scipy. |
| Lane config | [`roadguard/lane_config.py`](roadguard/lane_config.py) | Lanes, legal directions and counting line, one JSON file per camera. |
| Lane setup | [`roadguard/lane_setup.py`](roadguard/lane_setup.py) | Draw that config with the mouse. |
| Rules | [`roadguard/analytics.py`](roadguard/analytics.py) | Wrong way, counting and congestion. |
| Storage | [`roadguard/storage.py`](roadguard/storage.py) | SQLite log, snapshots and CSV export. |
| Live view | [`roadguard/live.py`](roadguard/live.py) | The command line app. |
| Dashboard | [`dashboard.py`](dashboard.py) | The Streamlit app for your own computer. |
| Website | [`webapp/app.py`](webapp/app.py) | The public version, made for many visitors on a small free server. |
| Live cameras | [`roadguard/live_cameras.py`](roadguard/live_cameras.py) | Public traffic cameras in California and London. |

### The rules

**Wrong way.** A vehicle is flagged once, and only when all of these are true:

1. its smoothed movement points more than 120° away from the legal direction,
2. this lasts for 1 second without a break,
3. it has moved at least one box-width in that time.

A parked vehicle's box trembles, but it never travels a box-width, so it does not trigger an alert.

**Counting.** Each track ID is counted once, when the bottom of its box crosses the line. A small dead zone around the line stops a waiting vehicle from being counted by jitter.

**Congestion.** *Low* means fewer vehicles than `medium_count`. *High* means at least `high_count` vehicles moving slower than `slow_px_per_s`. Everything else is *Medium*. You set these per lane in the JSON file. Speed is in pixels per second and not km/h, because the camera is not calibrated.

## Setup

You need Python 3.13. These commands are for Windows PowerShell.

```powershell
git clone https://github.com/Ariful1slamArif/CodeAlpha_ObjectDetectionAndTracking.git
cd CodeAlpha_ObjectDetectionAndTracking
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`. I have only tested on Windows 11. If the install fails with a path error on Windows, clone into a short folder such as `C:\roadguard`.

The YOLO weights (about 5 MB) download by themselves on the first run.

## Usage

**1. Get the demo clip** (20 MB, not stored in this repo):

```powershell
python scripts/download_demo.py
```

**2. Run the live view.** Press Q to quit.

```powershell
python -m roadguard.live --source data/videos/i495_demo.webm --config configs/i495_demo.json
```

**3. See the simulated wrong-way alerts:**

```powershell
python -m roadguard.live --source data/videos/i495_demo.webm --config configs/i495_simulated_wrong_way.json --stride 2
```

**4. Use your webcam.** Without lanes it only detects and tracks:

```powershell
python -m roadguard.live --source 0 --no-lanes
```

**5. Draw lanes for your own camera:**

```powershell
python -m roadguard.lane_setup --source 0 --output configs/my_camera.json --names "Inbound,Outbound"
```

Click the corners of a lane and press Enter, then click the start and end of its legal direction. Press L and click both ends of the counting line. U undoes a step and S saves.

**6. Open the dashboard:**

```powershell
streamlit run dashboard.py
```

Upload a video or pick the webcam, watch it being processed, then look at the counts, congestion over time and alert snapshots, and download the CSV and the annotated video.

![Dashboard](docs/dashboard.png)

## Website

The website, **[roadguard-arif.streamlit.app](https://roadguard-arif.streamlit.app)**, lets anyone try RoadGuard without installing anything:

- **Live cameras.** Watch public traffic cameras with detection on top. The California cameras are real live streams. The London cameras are 10-second clips that Transport for London replaces every few minutes.
- **Check a video.** Upload a road video of up to 100 MB. The first 60 seconds are analysed. This page asks for a [Google sign-in](#sign-in-with-google).

Run it on your computer:

```powershell
streamlit run webapp/app.py
```

It uses the same YOLO26 nano model in ONNX format. Without PyTorch, the server stayed under 400 MB of memory while running live cameras on my laptop. Every visitor gets a private folder, which is deleted 30 minutes after it was last used. Camera footage is never saved for download, visitors can only open cameras from a fixed list, and two analyses can run at the same time.

<details>
<summary>Host your own copy for free</summary>

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with GitHub and create an app from this repo with the main file `webapp/app.py` and Python 3.13.
2. For the sign-in, create an OAuth client of the type "Web application" in the [Google Cloud console](https://console.cloud.google.com/auth/clients). Add `https://YOUR-APP.streamlit.app/oauth2callback` as an authorised redirect URI.
3. Run this in your own terminal. It asks for your app address and the two Google values, checks them, and copies the finished `[auth]` block to your clipboard. It shows no secret and saves nothing.

```powershell
python scripts/make_secrets.py
```

4. In the app's **Settings > Secrets**, delete everything in the box, paste the block and save. Never commit it.

</details>

## Command line options

Useful options for the live view:

| Option | Meaning |
|---|---|
| `--weights yolo26s.pt` | use a larger or fine-tuned model |
| `--imgsz 960` | finds small vehicles better, but slower |
| `--stride 2` | process every 2nd frame of a file |
| `--save out.mp4` | save the annotated video |
| `--csv alerts.csv` | export the alerts of this run |

## Results

Measured on the full 31-second demo clip (920 frames, 1920x1080, 30 FPS) with YOLO26 nano. Hardware: a laptop with an Intel Core i5-1335U, 8 GB RAM and no dedicated GPU, running on battery under Windows 11.

| Setting | Counted inbound | Counted outbound | Counted in total | Wrong-way alerts | Processing speed |
|---|---|---|---|---|---|
| Manual count | 61 | 48 | **109** | 0 | |
| Default (`--imgsz 640`, every frame) | 59 | 40 | **99** | 0 | 2.8 FPS |
| `--imgsz 960 --stride 2` | 60 | 43 | **103** | 0 | 1.8 FPS |

The speed covers everything: reading, detecting, tracking, drawing and saving the annotated video.

![Tracking on the demo clip](docs/tracking.jpg)

How to read these numbers:

- **Manual count.** The row of pixels just above the counting line was stacked over time, so every passing vehicle shows up as one shape. The shapes were counted by eye, and unclear ones were checked in the original frames. This was finished before looking at the program's count on that line.
- **The totals are not an accuracy score.** A missed vehicle and a false count can cancel each other out in a total.
- **The settings were tuned on this same clip**, so expect worse results on other cameras.
- **What goes wrong.** Two vehicles close together can merge into one box, and small dark cars in the shade are missed. That is why the outbound side is weaker. Vans are often labelled as cars.
- **Speed.** On this laptop a file is processed slower than real time, and a webcam would update about 3 times per second. An NVIDIA GPU should be much faster, but I have not measured one.

**Simulated violation.** Nobody in the clip drives the wrong way. With the direction of the I-270 lane reversed in [`configs/i495_simulated_wrong_way.json`](configs/i495_simulated_wrong_way.json), the first 8.5 seconds (every 3rd frame) gave 12 alerts, all in that lane. Correctly driving vehicles in the other two lanes gave none.

## Tests

```powershell
python -m pytest
```

The tests use synthetic tracks, so they need no video or model: correct way, wrong way, parked, jittering and briefly hidden vehicles, line counting, ID stability, config checks and error messages.

## Limitations

- **No rickshaw or CNG class.** YOLO was trained on COCO, which has no rickshaw and no CNG auto-rickshaw. On Dhaka roads these can be missed, or mislabelled as a motorcycle, car or truck. This is the biggest gap for the place I want to use it.
- I tested on one clear daytime highway clip from the USA. I have not measured results at night, in rain or in dense mixed traffic. On a live California camera at night, headlight glare hid the cars and the model found none in the frame I checked.
- Small, fast or shaded vehicles are missed more often, as the outbound count shows.
- The camera must stay still. If it moves, the lanes have to be drawn again.
- SORT only looks at position and overlap, so an ID can change after a long occlusion.
- One lane has one straight legal direction. Split a sharp curve into several lanes.
- Congestion limits are set by hand for each camera.

## Future work

- Fine-tune YOLO on a Bangladeshi traffic dataset with rickshaw and CNG classes. This is the next step.
- Test on footage from Dhaka, including night and rain.
- Add appearance matching (Deep SORT) to keep IDs through longer occlusions.

## Privacy

RoadGuard does no face recognition and reads no number plates. When you run it yourself, snapshots, databases and videos stay on your computer and are ignored by git. The website deletes a visitor's files 30 minutes after they were last used. A snapshot is a normal picture, so a plate or person can still be visible in it. Store it with care and follow local law.

## Credits and licence

- Demo clip: [I495 towards i270 spur from bradley blvd](https://commons.wikimedia.org/wiki/File:I495_towards_i270_spur_from_bradley_blvd_20201123_171152609.webm) by G. Edward Johnson, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0). The images in `docs/` are made from it, with boxes and labels added, and resized.
- Live cameras: [California Department of Transportation (Caltrans)](https://cwwp2.dot.ca.gov/vm/streamlist.htm) and Transport for London. Powered by [TfL Open Data](https://tfl.gov.uk/info-for/open-data-users/).
- Detection: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), AGPL-3.0.
- Tracking method: Bewley et al., [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763), 2016.

The code is released under the [AGPL-3.0 licence](LICENSE), as required by Ultralytics YOLO.
