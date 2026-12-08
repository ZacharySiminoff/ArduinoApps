# 🐕 Robot Dog: user guide

A two-wheeled robot dog on an Arduino UNO Q. It understands plain-English
commands (typed on its web page or sent over MQTT), plans them with a small
language model running **on the board**, and carries them out with its
motors, IMU and camera: spinning, finding a person, walking up to them,
following them, staying put, and reporting back.

---

## 1. Quick start

1. **Plug in the dog.** The Robot Dog app starts on its own (it's the board's
   default app). Leave the dog still for the first few seconds: the IMU
   calibrates at startup.
2. **Open the web page:** `http://<board-ip>:7000`, currently
   **http://10.247.137.62:7000**. Your laptop must be on the same network.
3. **Wait for the language model.** The top bar shows `LLM warming`, which
   turns into `LLM ready` after about 2 minutes. Commands sent before then
   still work, but use the simpler keyword parser (see §7).
4. **Press _Arm motors_.** Nothing moves until you do.
5. **Send a command** in the *Command* box, e.g.
   `find a person, approach them, spin once and tell me you're done`.

**If the page won't load**, the board's IP has probably changed (for example
it joined a different Wi-Fi). Find the new address in Arduino App Lab or your
router's device list. Also update `HOSTS` in `tools/board_secrets.py` so
`tools/deploy.py` can reach it.

---

## 2. Safety

- **The dog always starts disarmed.** Only the **Arm motors** button on the web
  page arms it. No text or MQTT command can arm it.
- **Stopping:**
  - Web page: the red **STOP** button, or the **space bar**. This cancels the
    current command; the dog stays armed.
  - Remote: publish anything to `ME193/q/Zachary/stop`, or send the single word
    `stop` (or `halt` / `freeze`) as a command. This cancels the command **and
    disarms**. You must re-arm on the web page.
  - **Disarm motors** on the page also stops everything.
- **Automatic stops:**
  - The board stops the motors if it gets no fresh drive command for 0.3 s,
    for example if Python freezes or the page closes.
  - Speed is capped (200/255 on the motor driver, 50% for forward driving in
    the person skills).
  - The dog **never reverses**.
  - Person skills stop the moment the camera goes stale or loses the person.
  - If the board resets, the dog comes back disarmed.
- **The MQTT broker is public.** Anyone who knows the topic can send the dog
  commands. They can only make it move while you have it armed, so **stay
  with the dog while it's armed**.
- The camera is not an obstacle sensor. Use a clear floor.

---

## 3. The web page

From top to bottom:

| Section | What it does |
|---|---|
| **Arm / speed** | Arm or disarm the motors. The speed slider only affects the manual drive buttons. Errors show here in red. |
| **Status bar** (sticks to the top) | Mode (`disarmed`, `idle`, `planning`, `executing`, `stopped`), MQTT connection, LLM state, and what the current command is doing. |
| **Command** | Type a command and press Send. It goes through exactly the same path as an MQTT command. Below it is a log of recent commands: what the planner wrote, the plan, and the result. |
| **Camera** | Live view (~2 frames/s). Blue boxes are detected people, grey boxes other objects, and the **orange box is the person the dog is locked onto**. Below it: the person's position (0.5 = straight ahead) and **height** (% of frame, a rough distance). |
| **Person skills** | Buttons for *Find person*, *Approach* and *Follow 10 s*. **Standoff slider:** how big you must appear before the dog stops. Stand where you want it to stop, read your box's "height" under the camera, and set the slider to that. |
| **IMU heading** | Dial and number for the dog's heading. Left turn is positive, and it keeps counting past 360°. *Zero heading* resets it to 0. *Recalibrate* redoes the gyro calibration (keep the dog still for 2 s). |
| **Spin trick** | Spin left/right once or twice. |
| **Single wheel** | Hold to run one wheel, for checking wiring. |
| **Drive** | Hold-to-drive pad. Keyboard: arrow keys drive, space = stop. (Keys are ignored while you're typing in the command box.) |

---

## 4. Sending commands over MQTT

| | |
|---|---|
| Broker | `test.mosquitto.org`, **WebSocket** port `8080`, path `/mqtt` (`ws://test.mosquitto.org:8080/mqtt`) |
| Send commands to | `ME193/q/Zachary/cmd` (plain text, up to 512 characters) |
| Status | `ME193/q/Zachary/status`: JSON once a second and whenever the mode changes |
| Results | `ME193/q/Zachary/response`: JSON for every step of every command |
| Emergency stop | `ME193/q/Zachary/stop`: any message stops **and disarms** |

**Status message**, e.g.:
```json
{"online": true, "armed": true, "mode": "executing", "command_id": "7",
 "command": "spin left twice", "skill": "spin", "step": 1, "total_steps": 1,
 "yaw_deg": 72.5, "yaw_total_deg": 432.5, "vision_ok": true,
 "person_visible": false, "last_result": null, "last_error": null}
```
Send the text `status` to `…/cmd` to get one immediately. If the dog loses
its connection, the broker publishes `{"online": false}` on the status topic.

**Response messages**: each command moves through these states:
- `accepted`: includes the `plan`, which `planner` made it, and the model's raw
  `llm_output`
- `running`: one per step
- then one of:
  - `succeeded`
  - `failed`: includes the step that failed and why
  - `cancelled`: stop / disarm / you touched the drive buttons
  - `rejected`: never started; includes the `reason`

**Report topics are used exactly as written.** "say done on topic fred"
publishes to the topic `fred` (not `ME193/q/Zachary/fred`). Messages without a
topic go to `…/response`.

**Ways to send:**
- The web page's Command box.
- Any MQTT app that supports WebSockets, such as MQTT Explorer or the HiveMQ
  web client. Connect to `test.mosquitto.org:8080`, path `/mqtt`.
- Python (`pip install paho-mqtt`):
  ```python
  import paho.mqtt.client as mqtt, time
  c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
  c.ws_set_options(path="/mqtt")
  c.on_message = lambda c, u, m: print(m.topic, m.payload.decode())
  c.connect("test.mosquitto.org", 8080)
  c.loop_start()
  c.subscribe([("ME193/q/Zachary/response", 1), ("fred", 1)])
  time.sleep(1)
  c.publish("ME193/q/Zachary/cmd", 'spin left once and say "done!" on topic fred')
  time.sleep(30)
  ```

**One command at a time.** A command sent while another is planning or
running is rejected with `busy`. Wait for the result, or stop first.

---

## 5. Skills

A command becomes a plan of **up to 4 steps**, with a total of **about 60 s**.
Steps run in order. If a step fails, the plan stops there and later steps
(including any "I'm done" message) don't run.

| Skill | What it does | Limits / defaults | Needs armed? |
|---|---|---|---|
| **spin** | Turns in place, steered by the IMU, and stops within 5° of the target. | left or right; 1–2 turns; default left, 1 turn. Clockwise = right. | yes |
| **find** | Looks for a person: turns left in 30° steps, pausing ~1 s at each, then turns to face the person it finds. Never drives forward. | Gives up after one full turn or 30 s ("target_not_found"). | yes |
| **approach** | Turns to face the person and drives up to them, stopping at the standoff distance (slider). If they're already close, it just succeeds. | 15 s timeout. Fails if the person is lost for 2 s or two people overlap. | yes |
| **follow** | Keeps facing the person and holds the standoff distance for a set time, then stops. | 1–15 s, default 10. Fails if the person is lost for 2 s. | yes |
| **stay** | Sits still. | 1–30 s, default 5. | no |
| **display** | Writes text on the dog's LED matrix. Short text (1–2 letters) shows still; longer text scrolls across once. | 1–40 characters, plain letters/numbers/punctuation. Quote it for exact text. | no |
| **report** | Sends a message. It also scrolls across the LED matrix. | 1–200 characters. Exact quoted text if you quote it. Optional topic. | no |
| **report_yaw** | Sends the real IMU heading: wrapped (−180…180) and total turned. | Optional topic. | no |
| **report_seen** | Sends what the camera sees right now ("I see a person, a chair."). | Optional topic. Uses the object detector's labels, which are sometimes wrong. | no |

**Only people can be targets.** The detector finds people reliably, but
"find the ball" is rejected for now.

**The dog can't:** drive a distance or direction ("go forward 3 m"), fetch or
pick anything up, bark, change motor settings, or do more than 2 spins in a
row.

**LED matrix.** Besides the `display` skill, the matrix shows:
- **HI** once the language model is ready.
- Every outgoing `report` message.
- The result of each command: **SUCCESS**, **FAILED**, **REJECTED** or
  **STOP**.

Messages play one after another, so they don't cut each other off. These are rejected as `unsupported` or as an invalid plan.

---

## 6. Example commands

**These should work.** The model can still misread unusual phrasing, so check the plan in the log:

| You say | Plan |
|---|---|
| `spin left twice` | spin left 2 |
| `do two clockwise circles` | spin right 2 |
| `come here` | approach person |
| `go find somebody` | find person |
| `follow me for 8 seconds` | follow person 8 |
| `sit` / `stay for 12 seconds` | stay 5 / stay 12 |
| `show hello on your screen` | display "hello" |
| `display "GO TEAM" then spin left` | display "GO TEAM" → spin left 1 |
| `what's your heading?` | report_yaw |
| `hey buddy, what is in front of you?` | report_seen |
| `spin left twice and tell me your yaw` | spin left 2 → report_yaw |
| `find a person, approach them, spin once and say "I am done!" on topic fred` | find → approach → spin left 1 → report "I am done!" to `fred` |

**These get rejected, on purpose:**

| You say | Why |
|---|---|
| `spin 500 times` | turns must be 1–2 |
| `follow me for a minute` | follow is 1–15 s |
| `drive forward 10 meters`, `pick up the ball` | unsupported |
| `find a person, approach, follow 15 s, find again` | plan longer than ~60 s |
| any movement while disarmed | "disarmed: motors must be armed locally first" |

**Tips for the small language model:**
- Short, direct sentences work best.
- Put exact messages in **double quotes** (`say "good boy"`) and name topics as
  `on topic NAME`.
- If you didn't name a topic, the dog won't send to one. Any topic or quoted
  message in the plan must appear in your command, or the plan is rejected.
  This stops the model from inventing them.
- The model sometimes gets things wrong. Read `accepted → plan` in the log
  before relying on it, and keep a hand near STOP.

---

## 7. How it works

```
 text (web page or MQTT ME193/q/Zachary/cmd)
   │
   ▼
 language model on the board (Qwen 3.5 0.8B, llama.cpp)      ≈3 s
   writes a one-line plan:  find person ; approach person ; say "hi" to fred
   │        (camera detection pauses while it thinks, to free the CPU)
   ▼
 validator (plan.py): only known skills, values in range, ≤4 steps, ≤60 s,
 safe topics, topics/quotes must appear in your text. Anything wrong → rejected.
   │        (if the model's plan is rejected, the keyword parser gets a try)
   ▼
 scheduler: runs one step at a time, 20 times a second; stops on failure
   │
   ▼
 skills → (forward, turn) → left/right wheel effort → microcontroller → motors
                                         ▲
             IMU heading (20 Hz) ────────┤
             camera: person detection (~2 Hz) + tracker
```

- **Language model.** The model only ever picks skills and their settings. It
  never controls motors directly, so the worst a bad plan can do is run a
  legal skill. Its output is forced into a small fixed format (a grammar), and
  then checked again. The grammar leaves numbers open on purpose, so
  "spin 500 times" shows up as `spin left 500` and is rejected, rather than
  being silently changed to 2.
- **Keyword parser** (`rules_planner.py`). A simple word-matching planner used
  when the model isn't loaded yet, is unreachable, or produced a plan that got
  rejected. The `planner` field in each response says which one was used.
- **Microcontroller** (`sketch/sketch.ino`). Drives the Maker Drive's PWM
  inputs, enforces arm/disarm, the 0.3 s watchdog and the speed cap. It reads
  the MPU-6050 100 times a second and sends heading to Linux 20 times a
  second. It also draws text on the LED matrix. Scrolling advances one step
  per loop pass, so it never blocks the watchdog.
- **IMU heading.** At startup the board measures the gyro's drift and which way
  gravity points, then tracks rotation about "up". So the IMU can be mounted
  any way round. Heading is relative to power-on (or *Zero heading*) and
  drifts a few degrees per minute.
- **Vision.** The YOLOX-nano object detector processes about 2 frames a second,
  and each result is about 0.45 s old when it arrives. The tracker locks onto
  the largest confident person and sticks with them.
- **Steering with slow vision.** Each camera frame becomes a target heading:
  where the person was, plus the IMU heading at the moment the frame was
  taken. The IMU then steers to that heading 20 times a second. This is why
  the dog doesn't overshoot even though the camera is slow.
- **Distance.** The dog judges distance by how tall your box is in the frame.
  It's rough, and a low camera sees you full height until you're close. Hence
  the standoff slider.

---

## 8. Things you can tune

| Setting | Where | Default |
|---|---|---|
| Standoff (when approach/follow stop) | web page slider | 80% of frame height |
| Spin minimum turning power, gains | `python/spin.py` → `SpinConfig` | `min_turn 0.40`, `max_turn 0.6` |
| Person skills: forward power, turn power, camera field of view, timeouts | `python/visual.py` → `VisualConfig` | `fwd_min 0.35`, `fwd_max 0.5`, `hfov_deg 60` |
| Motor speed cap | `sketch/sketch.ino` `MAX_DUTY` and `python/main.py` `MAX_DUTY` | 200 / 255 |
| Wheel direction flips | `python/main.py` `LEFT_INVERT` / `RIGHT_INVERT` | off |
| Topic name | `python/main.py` `NAME` | `Zachary` |
| Language model | `python/main.py` `LLM_MODEL` **and** `app.yaml` `model:` | Qwen 3.5 0.8B (Gemma 3 1B is also installed) |
| Model prompt and examples | `python/llm_planner.py` `SYSTEM_PROMPT`, `FEW_SHOT` | — |
| Skills' allowed ranges | `python/plan.py` `SKILLS` | see §5 |

After changing anything, deploy (§10).

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| Page won't load | The IP changed, or the app isn't running. From the `ArduinoApps` folder run `python3 tools/deploy.py robot-dog`. |
| "LLM warming" for minutes | Normal for ~2 min after start. Commands meanwhile use the keyword parser. |
| Every movement command is rejected | The dog is disarmed or `STOPPED`. Press **Arm motors**. |
| Rejected `busy` | Another command is still planning or running. Wait, or press STOP. |
| Rejected `unsupported` / `invalid plan` | Rephrase more simply (see §6). The log shows what the model wrote. |
| Find/approach fails `vision_stale` | The camera has stalled. Check the camera view; redeploy if it stays dark. |
| Approach fails `target_lost` / `ambiguous_target` | The person left the frame, or two people overlapped. Stand alone in view. |
| Heading drifts or "IMU calibrating" won't clear | Keep the dog completely still and press **Recalibrate**. |
| Spins too slowly or stalls on carpet | Raise `min_turn` in `spin.py` (and `VisualConfig.min_turn` for find/approach). |
| Approach won't start rolling | Raise `fwd_min` in `visual.py`. |
| Board shuts off, especially while the model is thinking | The power supply is too weak. The model plus camera is the heaviest load. Use a stronger supply or battery. |
| Deploy fails with an OpenOCD / "gpio line swdio" error | Another app is holding the microcontroller (often right after boot). Run the deploy again. |

---

## 10. For developers

**Wiring**
- Cytron Maker Drive:
  - Left motor on M1: M1A = **D3**, M1B = **D6**
  - Right motor on M2: M2A = **D9**, M2B = **D10**
  - Maker Drive GND to UNO Q GND. Don't connect its 5 V output to the board.
- MPU-6050 on SDA / SCL / 3.3 V / GND.
- USB webcam.

**Files** (`robot-dog/`)

| File | Role |
|---|---|
| `sketch/sketch.ino` | Microcontroller: motors, watchdog, arm/disarm, IMU heading, telemetry |
| `python/main.py` | Wires everything together: web page, MQTT, planner thread, scheduler, 20 Hz loop |
| `python/llm_planner.py` | Prompt, grammar, plan-line parser for the on-board model |
| `python/rules_planner.py` | Keyword planner (fallback) |
| `python/plan.py` | Plan validation and grounding checks |
| `python/scheduler.py`, `python/steps.py` | Runs plans step by step; one runner per skill |
| `python/spin.py`, `python/visual.py` | Spin, find/approach/follow controllers |
| `python/vision.py` | Camera + detector worker, person tracker |
| `python/mqtt_io.py` | MQTT over WebSockets |
| `python/led.py` | LED matrix message queue |
| `assets/` | Web page |
| `tests/` | Off-board tests (no board needed) |
| `tools/llm_eval.py` | Scores the language model on ~27 commands (runs on the board) |

**Common commands** (from the `ArduinoApps` folder):
```bash
python3 tools/deploy.py robot-dog                       # copy + restart the app
python3 tools/deploy.py --cmd "arduino-app-cli app logs /home/arduino/ArduinoApps/robot-dog --tail 50"
robot-dog/.venv/bin/python -m pytest robot-dog/tests    # run the tests on your laptop
```
The app starts at power-on because it's the board's default app:
`arduino-app-cli properties set default /home/arduino/ArduinoApps/robot-dog`.
