# 🔐 Finger Lock

A combination lock for a safe that you open by holding up fingers to a camera.
A PyTorch convolutional neural network, built from scratch, looks at each camera
frame and decides whether 0, 1, 2, 3, 4 or 5 fingers are showing. You enter a
3-digit code one digit at a time, and the right code drives a motor to open
the lock.

## Hardware

| Part | UNO Q |
|---|---|
| USB camera | USB-C hub on the UNO Q |
| Push button | between **D2** and **GND** (the internal pull-up is used, so no resistor is needed) |
| Motor | **D3** drives it through a transistor/MOSFET or motor-driver board |

D3 is a 3.3 V logic pin that can only supply a few milliamps. Never connect a
motor straight to it. Use a logic-level MOSFET (with a flyback diode across
the motor) or a driver board whose input accepts 3.3 V. Give the motor its own
power supply and connect that supply's ground to the UNO Q's GND.

D3 goes HIGH for **0.2 s** to open the lock, and again for 0.2 s when you
press the button to lock it.

## Using the lock

1. Press the button (or the **space bar** on any computer viewing the web
   page). The lock is ready for a code. Pressing it again while you're
   entering a code starts over.
2. Hold up the first digit (0–5 fingers). Once the camera sees the same count
   for **1.5 s** with at least 60% confidence, that digit is accepted. Brief
   flickers don't reset the timer.
3. To enter the same digit twice, drop your hand (or show something else) for
   a moment between them.
4. After the third digit: if the code is right, the motor opens the lock. If
   it's wrong, press the button and try again. If no new digit comes within 20 s,
   code entry is cancelled.
5. While unlocked, pressing the button locks the safe again.

The code starts as **123**. Change it on the web page; this only works while
the safe is unlocked. Whether the safe is locked, and the code, are saved on
the board in `data/lock_state.json` and survive restarts.

These timings are at the top of `python/main.py` (`HOLD_SECONDS`,
`MIN_CONFIDENCE`, `ENTRY_TIMEOUT`, `MOTOR_PULSE_MS`, ...).

## Web page

The board joins the home Wi-Fi by default and runs this app when it powers on.
Open **http://MyBoard.local:7000** (or http://192.168.0.86:7000) from any
device on the same network.

- **Lock** tab: live camera view, what the network thinks it sees (with
  confidence bars for 0–5), the digits entered so far with a fill bar showing
  how long the current digit has been held, and whether the safe is locked.
  The **space bar** (or the **Press the button** button) does the same thing
  as the real button.
- **Collect data** tab: take training photos (below).

The live video shows at the top of both tabs. It runs at up to 15 frames a
second. In dim light the camera's auto-exposure slows it down (to about 7 fps),
so more light gives a smoother preview.

## See what the AI sees (Grad-CAM)

Press **🔥 Show what the AI sees** under the video. A heatmap glows over the
parts of the image the network used for its answer: bright yellow/red
pushed it hardest toward that answer, and faint purple barely mattered. Open
the page with `?heatmap=1` at the end of the address
(http://MyBoard.local:7000/?heatmap=1) to start with it on, which is handy for demos.

- **Explain**: by default it explains the top guess. Tap a bar under "What
  the camera sees" (or use the menu) to see why it *would* say a different
  number. For example, show 3 fingers and tap 4 to see what makes it think of 4.
- **Smooth / Medium / Detailed**: which layer the explanation comes from.
  **Smooth**, the default, uses the last conv layer (a 3×5 grid), right before
  the network averages its features and decides. It gives one clean blob that
  stays put from frame to frame. **Medium** (layer 4, 7×10) and **Detailed**
  (layer 3, 15×20) show finer detail, but they mostly follow edges (including the
  tape) and flicker, so they look like noise live.

**Making it readable.** The first version used the Detailed layer and showed
every value, and it looked like noise. Compared on consecutive photos from
real holds, three display choices made the difference:

1. **The Smooth layer**: at the last conv layer each feature already covers
   the whole hand, so the map is one blob in the place that decided the answer.
2. **Hide weak spots**: anything under 40% of the hottest spot isn't drawn,
   and the grid is smoothly interpolated so it reads as one soft glow.
3. **Average over time** (~0.3 s) in the browser, so it doesn't jump around,
   and **fade by confidence**: the glow is only as strong as the network's
   probability for the answer being explained.

Other methods tried: LayerCAM (speckled at these layers) and occlusion
(covering patches of the image and measuring the drop in confidence: meaningful
but blocky, and ~50 forward passes per map, too slow for live video on the board).

**How it works.** Grad-CAM (Selvaraju et al., 2017) asks which features
mattered for one answer:

1. Run the image forward and keep the chosen conv layer's activations A
   (channels × h × w).
2. Backpropagate the score of the answer being explained to A. The gradient
   says how much each spot in each feature map would change that score.
3. Average each channel's gradient into one weight: how much that feature
   map helps the answer.
4. Heatmap = ReLU(Σ weight × feature map), scaled to 0–1. The ReLU keeps
   only the parts that pushed *toward* the answer.

The board computes it (one forward + one backward pass: ~31–35 ms instead of
~26 ms for a plain prediction) and sends the tiny grid, 15 numbers for Smooth.
The browser colours it and stretches it smoothly over the video, so the
board does no image work. It only runs while a page has the toggle on, and
it turns itself off within 5 s of the page closing. The prediction rate is
capped so the network can never take more than ~40% of its CPU share.

`train.py` uses it too: each photo in `training/mistakes.jpg` sits next to
its heatmap for the *wrong* guess, showing what fooled it. One thing the
heatmaps found: for some photos the network looks at the **black tape edge**
at the bottom of the box, not just the hand. Photos with the hand in
different spots, or more varied backgrounds, teach it to ignore that.

## Training the network

Training happens on your laptop, never on the UNO Q.

### 1. Collect photos (on the web page)

Open the **Collect data** tab on your laptop. Hold up some fingers to the
camera and **hold down the matching key, 0–5**. A quick tap takes one photo.
Holding the key takes 4 photos a second until you let go, with a white flash on the video for
each photo and a red counter in the corner. On a phone, press and hold the
on-screen 0–5 buttons instead. The keys only take photos while the Collect tab is
open. If the page loses the key release (for example, you switch windows),
the board stops on its own within a second.

For hands-free shooting, open **Timed burst**, pick the count, and press
**Start**: after a 3-second countdown it takes 40 photos.

Photos are saved on the board as 160×120 JPEGs in `data/images/<count>/`.
Each hold is one "burst" in the list, and you can delete it if your hand was
wrong.

- Move your hand around while you hold the key: nearer and farther, side to side,
  tilted, palm and back of the hand.
- Use both hands and different finger combinations for the same count.
- For **0**, record fists *and* photos with no hand in view.
- Record where the lock will actually be used, in its lighting.
- Do many short holds (8+ per count, 15–25 photos each) rather than a few long
  ones, moving to a new position between holds. Delete a hold if something
  went wrong.
- Spread your fingers apart and keep the whole hand in view.

### 2. Download and train (on your laptop)

From the `ArduinoApps` folder:

    finger-lock/training/.venv/bin/python finger-lock/training/get_data.py
    finger-lock/training/.venv/bin/python finger-lock/training/train.py

`get_data.py` copies the photos into `finger-lock/training/data/images`.
`train.py` trains the network and saves `finger-lock/python/finger_model.pt`.
It uses the Mac's GPU (MPS) when available. With ~900 photos it takes under a
minute; it grows with the number of photos.

It also writes:
- `training/last_training.txt`: everything it printed, including the
  confusion matrix (which counts get mistaken for which).
- `training/mistakes.jpg`: test photos it got wrong, each next to a Grad-CAM
  heatmap of what made it guess wrong. If a label there is actually wrong
  (hand half out of view, fingers stuck together), delete that hold on the
  web page and train again.

T## How the network works

`python/finger_net.py` is shared by the laptop trainer and the board, so both
use the exact same layers and image preparation.

    3 × 120 × 160   colour image
    2×2 average                                       →    3 × 60 × 80
    conv 5×5 →  32, batch norm, ReLU, 2×2 max pool    →   32 × 30 × 40
    conv 3×3 →  48, batch norm, ReLU, 2×2 max pool    →   48 × 15 × 20
    conv 3×3 →  64, batch norm, ReLU, 2×2 max pool    →   64 ×  7 × 10
    conv 3×3 →  96, batch norm, ReLU, 2×2 max pool    →   96 ×  3 ×  5
    conv 3×3 → 128, batch norm, ReLU, 2×2 max pool    →  128 ×  1 ×  2
    average → 128 numbers → dropout 30% → linear → 6 scores (0–5 fingers)

About 211k weights. It takes ~36 ms per frame on the UNO Q, and the app runs
it 8 times a second (about 14% of the board's CPU in total).

### Why this design

The first version had 3 conv layers feeding a linear layer with 19,200
inputs. Tested on holds it had never seen, it got **38%** right. That linear
layer has a separate weight for every position in the image, so it
memorized where things were in the training photos instead of learning what
fingers look like.

Each design was trained 3 times, each time holding out a different hold of
every count:

| Design | Test accuracy | ms/frame on UNO Q |
|---|---|---|
| 3 conv → big linear (first version) | 38% | 51 |
| 3 conv + batch norm → average → linear | 45% | 101 |
| 5 conv + batch norm → average → linear | 62% | 68 |
| half-size image, 5 conv + batch norm → average → linear | 64% | 36 |
| ...+ no mirroring, 100 epochs, label smoothing, weight decay | **77%** | 36 |

- **More conv layers**: each conv + pool lets the network see a bigger area.
  After five, every feature covers the whole hand, so it can capture "how
  many fingers" wherever the hand is. Averaging those features feeds a tiny
  linear layer (774 weights) that can't memorize positions.
- **Batch norm** keeps each layer's outputs in a steady range, so training is
  quicker and more reliable.
- **Half-size input**: fingers are still clear at 80×60, and it's 4× less
  work, so it's the fastest on the board.
- **No mirroring**: in this box the hand always comes in from the right, so
  mirrored photos (hand from the left) were wasted effort. Use `--mirror` to
  turn it back on.
- **Label smoothing** (aim for ~90% confidence, not 100%) and **weight
  decay** keep it from becoming overconfident on the training photos.
- **Cross-entropy loss**, because this is a choice between categories, not a
  number to estimate. On the board, softmax turns the 6 scores into
  probabilities, and the last 3 predictions are averaged.
- **Data augmentation**: each time a photo is used for training, it is
  randomly rotated (±20°), shifted (up to 12.5%), zoomed (±15%), and given
  different brightness, contrast and colour tint. `--no-augment` turns it
  off so you can compare.
- **Honest testing**: photos from one hold are nearly identical, so a whole
  hold goes either into training or into testing, never both. Then the final
  model is retrained on every photo, and the test score is the estimate of
  how it will do.
- Rarer counts are weighted up in the loss so an uneven dataset doesn't bias
  the answers.

### Getting better accuracy

The network has reached the point where the photos are the limit: bigger or
longer-trained versions all scored about the same (75–77%). What helps now:

1. **More separate holds**: 8+ per count, each from a new hand position.
   Each hold is one new example of variety. 60 photos in one hold are
   nearly the same photo 60 times.
2. **Clear finger counts**: fingers spread apart, the whole hand in view,
   thumb visible for 5.
3. **Delete bad holds**, found with `training/mistakes.jpg`.

tical, so a whole
  burst goes either into training or into testing, never both. About 20% of
  each count's bursts are held out, and the script prints a confusion matrix
  for them (which counts get mistaken for which).
- Rarer counts are weighted up in the loss so an uneven dataset doesn't bias
  the answers.
- The model from the epoch with the best test accuracy is the one saved.

## Files

| Path | Runs on | What it does |
|---|---|---|
| `python/main.py` | board | camera, predictions, code entry, data collection, web page backend |
| `python/finger_net.py` | both | the network and image preparation |
| `python/finger_model.pt` | board | the trained network (made by `train.py`) |
| `sketch/sketch.ino` | board MCU | debounced button on D2, motor pulses on D3 |
| `assets/` | browser | the web page |
| `training/get_data.py` | laptop | downloads the photos from the board |
| `training/train.py` | laptop | trains the network |
| `analysis/` | laptop | delay / speed / accuracy analysis: UNO Q vs laptop ([LATENCY_ANALYSIS.md](analysis/LATENCY_ANALYSIS.md)) |

`training/` and `analysis/` are listed in `.deployignore`, so they're never copied to the board.
