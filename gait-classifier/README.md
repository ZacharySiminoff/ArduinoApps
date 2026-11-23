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
5. **Route guide:** open `http://<board-ip>:7000/guide.html` (or tap
   **Route guide →** at the top of the main page). See below.

## Route guide: Burden → Nolop

A phone page (`guide.html`) that learns to guide someone from Burden to
Nolop by imitating you. It is built on the step counter: the guide's only
input is the counted steps, never raw IMU data. The step counter must be
trained first.

### Using it

1. **Expert walks.** Stand at Burden, press **Record expert walk**, and tap
   the first instruction as you set off. Don't tap on every step (the step
   counter counts those); tap only where the instruction changes:
   - **Forward / Upstairs / Downstairs** say what to keep doing. Tap one when
     that changes, e.g. Upstairs at the bottom of a staircase, Forward at
     the top. Tapping the one you're already doing does nothing.
   - **Turn left / Turn right** are one tap at the corner, where a guide
     should say it. Afterwards you carry on as before (forward, or upstairs
     if the turn is on a stair landing), so there's no need to tap Forward.
     Tapping the same turn twice within 1.5 s counts once.
   - **At Nolop** when you arrive, which saves the walk.

   Do at least 3 walks with the same instructions in the same places. The
   guide retrains (~20 s) after every saved walk. To see how well it guides,
   press **Score it on held-out walks** on the page. That retrains once per
   walk, so it takes a minute or two and keeps the board busy; don't do it
   during a walk.
2. **DAgger runs.** Press **Start DAgger run** and tap the first instruction.
   From then on the *guide* gives the instructions (on screen and spoken),
   and you keep tapping the right ones exactly as on an expert walk. "You
   say:" shows when you and the guide disagree. The run is added to the
   training data. Each walk in the list shows how often the guide agreed
   with you.
3. **Guide me.** Press **Guide me to Nolop** at Burden and follow the
   spoken instructions. Nothing is saved. It stops by itself when it
   says you've arrived.

Keep the phone's screen on during a run. **Use the phone's hotspot for
walks** (`http://172.20.10.12:7000/guide.html`, set up as described
below). On campus Wi-Fi the board on your ankle and the phone move
between access points while you walk, and the connection stalled for up
to ~20 s at a time. That made the page feel slow, and the guide's spoken
instructions would arrive late. On the hotspot they stay a meter apart.
Taps carry the phone's own time, so a tap that reaches the board late is
still put back where you made it when the walk is saved. The run screen
warns you when the board has gone quiet.

### How it works (`python/route_policy.py`, `python/route_guide.py`)

- **The route** is the sequence of instructions you tapped, for example
  forward › left › upstairs › forward › right › … › arrived. Turns are
  shown for 3 s and spoken, then the screen goes back to what you should
  be doing. It comes straight from
  your expert walks; if they disagree, the most common sequence wins, and
  walks that don't match are listed as "left out".
- **The state**, updated at every counted step: how many instructions have
  been given, steps since the current one was given, and total steps since
  Burden.
- **The policy** is a small PyTorch network (2 × 64 units) that outputs the
  probability that you would give the next instruction now. Over 0.5, the
  guide gives it. On expert walks every counted step is one training
  example (behaviour cloning).
- **DAgger:** in a DAgger run the guide's own timing drives the state, so it
  visits states your walks never produce, such as running a few steps late.
  At each step the label is "advance" if you are further along the route
  than the guide, otherwise "wait". These examples are added to all earlier
  ones and the network is retrained.

Why it only decides *when*, not *which* instruction: a first version let the
network pick any instruction at every step. In simulated walks, DAgger made
that version worse (correct steps fell from 88% to 69%) because it learned to
take instructions back and repeat them: from step counts alone, "the guide
was early" looks the same as "the corner is here". Walking a fixed sequence,
the guide can be early or late but can't flicker, skip, or go backwards.

**What DAgger fixed in simulation:** with plain cloning, "advance" is a
rare label, so the guide tends to move on a few steps late, and it got later
as more walks were added. DAgger runs label exactly those overdue states. In
simulated walks with 3% walk-to-walk variation in step count, three extra
DAgger runs left 64% of instructions on time (±3 steps), against 52% after
three extra expert walks. With 6% variation the figures were 43% and 38%.
The limit is the step counter itself: if your step count for the same
stretch varies by 5% between walks, no step-only guide can place a corner
200 steps in more precisely than about ±10 steps.

**Scores on the page:** each saved walk is held out in turn. The guide is
trained on the others, guides through the held-out walk's steps on its own,
and is compared with your taps: instructions on time (±3 steps), average
timing (early or late), and instructions that were more than 15 steps off
or never given. A
"step timetable" baseline is scored the same way. It switches at the step
counts of your median walk, with no learning.

**Files:** walks are saved on the board as `data/route/<demo|dagger>_<time>.csv`
(raw IMU plus a `tap` column holding the instruction number + 1) and a
`.json` with the per-step states and labels the policy trains on. The policy
is `data/route/policy.pt`.

Walks saved before turns became one-off taps (when Forward was tapped
again after every turn) are converted automatically when loaded.

**Limitations:**
- Stairs are counted by the step counter, which was trained on level
  walking, so stair counts may be off. That is consistent between walks,
  so the guide learns it, but it will be noisier there.
- Every instruction change waits for a counted step, which arrives about
  1 s late (the step counter's look-ahead). The guide learns your tap
  timing from that same delayed count, so this mostly cancels out.
- If you stop walking, the guide stops too, because nothing changes
  without a step.
- It can't tell if the walker went the wrong way. It only knows steps.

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
