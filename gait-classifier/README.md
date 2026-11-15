# 🏃 Gait Classifier

A wearable built from an Arduino UNO Q and an MPU-6050 IMU. It classifies
**standing still, walking, running, and biking** (biking can also be
air-biking on your back). It uses two k-nearest-neighbour models and no
neural nets.

## Hardware

| MPU-6050 | UNO Q          |
|----------|----------------|
| VCC      | 3.3V           |
| GND      | GND            |
| SCL      | SCL (header)   |
| SDA      | SDA (header)   |

Strap the board and sensor to the **outside of the ankle**, with the sensor
held firmly against the leg so it can't flop around. Use the same placement
and orientation for training and testing. Power the board from a USB power
bank and open the web page on a phone on the same Wi-Fi, or on the phone's
hotspot (see **Using it away from Wi-Fi** below).

## How it works

**Sampling (sketch):** the STM32 reads the MPU-6050 over I2C at **50 Hz**, with
±16 g and ±2000 °/s ranges and the sensor's ~21 Hz low-pass filter. Walking,
running, and pedalling all fall below about 5 Hz (impact harmonics go up to
about 15–20 Hz), so 50 Hz captures them without aliasing. Each sample goes to
Python over the Bridge.

**Windows:** the signal is cut into **2.56 s windows (128 samples)**, which is
long enough to hold at least two strides or pedal turns. Training windows
overlap by 50%. The live classifier runs every 0.5 s and averages the kNN
votes over the last 3 windows.

**Model 1 (peak, one direction):** a single feature, the peak |acceleration|
along one axis in the window. The axis is chosen automatically by
cross-validation, or you can pick it on the web page.

**Model 2 (all IMU outputs):** 34 features: mean, std, min, and max of all six
channels (accel x/y/z, gyro x/y/z); mean, std, and max of |a| and |ω|; and the
dominant frequency of |a| and |ω| with its share of the spectral power.

Both models use **kNN (k = 5 by default)** on z-scored features with a majority
vote, written in numpy (`python/gait_model.py`).

**Evaluation:** blocked 5-fold cross-validation. Each recording is split into
5 contiguous time blocks, and each block is predicted by a model trained on
everything else. The web page shows accuracy and a confusion matrix for both
models.

**Step counter (`python/step_model.py`):** a small PyTorch 1-D convolutional
network, trained on the board. While walking you tap the phone each time the
**sensor foot** lands, so the network learns one strike per stride, and the
step count is that number × 2. (Counting both feet from one ankle missed
steps of the far foot and caused false counts.) Steps are only counted while
the ankle is rotating faster than 40 °/s, so a board lying still counts 0.
A peak detector is fitted to the same data as a baseline to compare against.

**Distance:** steps × step length. Step length is learned from walks over
a measured distance and grows with cadence when walks at different paces are
available.

**Test runs (uncertainty):** step tests (walk and tap) and distance tests
(walk a marked distance) are saved separately and never used for training.
Each test is scored with the current model. The page shows each run's
error, the spread between runs (SD), a 95% confidence interval for the average
error (Student t), and for steps, the error in every 10-second stretch.

## Using it

1. Deploy: `python3 tools/deploy.py gait-classifier`, then open
   `http://<board-ip>:7000`.
2. Under **Record training data**, choose a length (30 s default) and a
   countdown. Tap **Record walk**, put the phone away, and walk until the
   progress bar finishes. Do the same for still, run, and bike. More than one
   recording per activity (for example, on different days) makes the models
   more robust.
3. The models retrain automatically after every recording. **Current gait**
   shows both models' live predictions.

4. **Steps & distance:** record tapped walks (tap the sensor foot), press
   **Train step counter** (~80 s on the board), then do measured walks for
   step length. Use sections 3 and 4 to test it; each test shows its error
   when you finish.

### Using it away from Wi-Fi

The board can join your iPhone's Personal Hotspot. Once, while the board is on
home Wi-Fi, open Settings → Personal Hotspot on the iPhone (turn on Allow
Others to Join and Maximize Compatibility), then run:

    python3 tools/add_hotspot.py

Pick the hotspot from the list and type its password. After that, turn on the
hotspot before powering the board and open **http://172.20.10.12:7000** on
the iPhone.

iPhone hotspots use 172.20.10.x addresses, which overlapped the app's Docker
network (172.20.0.0/16), so phone traffic couldn't reach the page. The board
now has a small placeholder Docker network, `reserve-172-20`, holding
172.20.0.0/24, so the app gets 172.21.x instead. Don't delete it.

Recordings are saved on the board as
`data/<activity>/<activity>_<timestamp>.csv` with columns
`ax,ay,az,gx,gy,gz` (g and °/s, 50 Hz). Download them from the web page or
delete bad takes there.
