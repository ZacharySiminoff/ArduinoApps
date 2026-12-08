// Robot dog: microcontroller side (motors).
//
// Motor driver: Cytron Maker Drive, A/B inputs, one PWM pin per direction.
//   Left motor  (Maker Drive M1):  M1A = D3, M1B = D6   (timer 3)
//   Right motor (Maker Drive M2):  M2A = D9, M2B = D10  (timer 4)
//   Maker Drive GND must be connected to UNO Q GND.
//
// Per motor:  A = PWM, B = 0 -> one way;  A = 0, B = PWM -> the other way;
//             A = 0,   B = 0 -> stopped.
//
// Safety:
//   - Motors are disarmed (off) at power-up and after every reset.
//   - Python must call arm(1) before any drive command does anything.
//   - Drive commands expire: if no set_drive arrives for WATCHDOG_MS, the
//     motors stop. Python keeps re-sending the setpoint while it wants motion.
//   - |duty| is capped at MAX_DUTY no matter what Python asks for.
//   - Nothing here blocks: a missing IMU never stops the motor watchdog.
//
// IMU: MPU-6050 on the header I2C pins (SDA/SCL, 3.3V, GND), read at 100 Hz.
//   At startup (and on request) it calibrates for 2 s while the dog is still:
//   gyro bias, plus which way gravity points. Yaw rate is the gyro projected
//   onto "up", so the sensor can be mounted in any orientation.
//   Yaw is continuous (not wrapped), degrees, left turn (CCW from above) = +.
//   It's a relative gyro heading since boot / last zero, and it drifts.
//
// Telemetry to Python at 20 Hz: Bridge.notify("telemetry", yaw_deg,
//   rate_dps, imu_state, armed)   imu_state: 0 none, 1 calibrating, 2 ok
//
// LED matrix (13x8): Bridge.call("led_text", "HELLO"). Text that fits is shown
// still (until replaced); longer text scrolls left once, then the matrix
// clears. Scrolling is stepped from loop() so it never blocks the watchdog.

#include <Arduino_RouterBridge.h>
#include <Wire.h>
#include <ArduinoGraphics.h>
#include <Arduino_LED_Matrix.h>

const int LEFT_A = 3;
const int LEFT_B = 6;
const int RIGHT_A = 9;
const int RIGHT_B = 10;

const unsigned long WATCHDOG_MS = 300;
const int MAX_DUTY = 200;   // out of 255

bool armed = false;
bool driving = false;
unsigned long lastCommandMs = 0;
int leftDuty = 0;
int rightDuty = 0;

void writeMotor(int pinA, int pinB, int duty) {
  if (duty > MAX_DUTY) duty = MAX_DUTY;
  if (duty < -MAX_DUTY) duty = -MAX_DUTY;
  if (duty > 0) {
    analogWrite(pinB, 0);
    analogWrite(pinA, duty);
  } else if (duty < 0) {
    analogWrite(pinA, 0);
    analogWrite(pinB, -duty);
  } else {
    analogWrite(pinA, 0);
    analogWrite(pinB, 0);
  }
}

void stopMotors() {
  writeMotor(LEFT_A, LEFT_B, 0);
  writeMotor(RIGHT_A, RIGHT_B, 0);
  leftDuty = 0;
  rightDuty = 0;
  driving = false;
}

// ---------------- IMU ----------------

const uint8_t REG_SMPLRT_DIV = 0x19;
const uint8_t REG_CONFIG = 0x1A;
const uint8_t REG_GYRO_CONFIG = 0x1B;
const uint8_t REG_ACCEL_CONFIG = 0x1C;
const uint8_t REG_ACCEL_XOUT_H = 0x3B;
const uint8_t REG_PWR_MGMT_1 = 0x6B;
const float ACCEL_LSB_PER_G = 8192.0;   // +-4 g
const float GYRO_LSB_PER_DPS = 65.5;    // +-500 dps

const unsigned long IMU_PERIOD_US = 10000;      // 100 Hz
const unsigned long TELEMETRY_PERIOD_MS = 50;   // 20 Hz
const int CAL_SAMPLES = 200;                    // 2 s
const float CAL_MAX_GYRO_SPREAD_DPS = 3.0;      // moved during calibration -> retry

enum ImuState { IMU_NONE = 0, IMU_CALIBRATING = 1, IMU_OK = 2 };
int imuState = IMU_NONE;
uint8_t mpuAddr = 0;
unsigned long nextImuUs = 0;
unsigned long lastImuUs = 0;
unsigned long lastFindMs = 0;
unsigned long lastTelemetryMs = 0;
int imuFailures = 0;

float gyroBias[3] = {0, 0, 0};
float up[3] = {0, 0, 1};        // unit vector, sensor frame
float yawDeg = 0;
float yawRateDps = 0;

// calibration accumulators
int calCount = 0;
float calGyro[3], calAcc[3], calGyroMin[3], calGyroMax[3];

void writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

bool findMpu() {
  const uint8_t candidates[] = {0x68, 0x69};   // AD0 low / high
  for (uint8_t addr : candidates) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      mpuAddr = addr;
      return true;
    }
  }
  return false;
}

void setupMpu() {
  writeReg(REG_PWR_MGMT_1, 0x01);    // wake up, clock from X gyro PLL
  delay(50);
  writeReg(REG_SMPLRT_DIV, 0x00);
  writeReg(REG_CONFIG, 0x03);        // low-pass ~44 Hz for 100 Hz sampling
  writeReg(REG_GYRO_CONFIG, 0x08);   // +-500 dps
  writeReg(REG_ACCEL_CONFIG, 0x08);  // +-4 g
}

bool readMpu(float acc[3], float gyro[3]) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(REG_ACCEL_XOUT_H);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(mpuAddr, (uint8_t)14) != 14) return false;
  int16_t raw[7];  // ax ay az temp gx gy gz
  for (int i = 0; i < 7; i++) {
    uint8_t hi = Wire.read();
    uint8_t lo = Wire.read();
    raw[i] = (int16_t)((hi << 8) | lo);
  }
  for (int i = 0; i < 3; i++) {
    acc[i] = raw[i] / ACCEL_LSB_PER_G;
    gyro[i] = raw[4 + i] / GYRO_LSB_PER_DPS;
  }
  return true;
}

void startCalibration() {
  calCount = 0;
  for (int i = 0; i < 3; i++) {
    calGyro[i] = 0;
    calAcc[i] = 0;
    calGyroMin[i] = 1e9;
    calGyroMax[i] = -1e9;
  }
  imuState = IMU_CALIBRATING;
}

void calibrationStep(const float acc[3], const float gyro[3]) {
  for (int i = 0; i < 3; i++) {
    calGyro[i] += gyro[i];
    calAcc[i] += acc[i];
    if (gyro[i] < calGyroMin[i]) calGyroMin[i] = gyro[i];
    if (gyro[i] > calGyroMax[i]) calGyroMax[i] = gyro[i];
  }
  if (++calCount < CAL_SAMPLES) return;

  bool still = true;
  for (int i = 0; i < 3; i++) {
    if (calGyroMax[i] - calGyroMin[i] > CAL_MAX_GYRO_SPREAD_DPS) still = false;
  }
  float n = sqrtf(calAcc[0] * calAcc[0] + calAcc[1] * calAcc[1] + calAcc[2] * calAcc[2]);
  if (!still || n < 0.5f) {   // moved, or nonsense gravity: try again
    startCalibration();
    return;
  }
  for (int i = 0; i < 3; i++) {
    gyroBias[i] = calGyro[i] / CAL_SAMPLES;
    up[i] = calAcc[i] / n;
  }
  yawDeg = 0;
  yawRateDps = 0;
  imuState = IMU_OK;
}

void imuStep() {
  unsigned long nowUs = micros();

  if (imuState == IMU_NONE) {
    if (millis() - lastFindMs < 1000) return;
    lastFindMs = millis();
    if (findMpu()) {
      setupMpu();
      imuFailures = 0;
      lastImuUs = 0;
      nextImuUs = micros();
      startCalibration();
    }
    return;
  }

  if ((long)(nowUs - nextImuUs) < 0) return;
  nextImuUs += IMU_PERIOD_US;
  if ((long)(nowUs - nextImuUs) > (long)(5 * IMU_PERIOD_US)) nextImuUs = nowUs + IMU_PERIOD_US;

  float acc[3], gyro[3];
  if (!readMpu(acc, gyro)) {
    if (++imuFailures >= 5) imuState = IMU_NONE;   // unplugged: go back to searching
    return;
  }
  imuFailures = 0;

  float dt = lastImuUs ? (nowUs - lastImuUs) * 1e-6f : 0;
  lastImuUs = nowUs;

  if (imuState == IMU_CALIBRATING) {
    calibrationStep(acc, gyro);
    return;
  }

  yawRateDps = (gyro[0] - gyroBias[0]) * up[0] +
               (gyro[1] - gyroBias[1]) * up[1] +
               (gyro[2] - gyroBias[2]) * up[2];
  if (dt > 0 && dt < 0.1f) yawDeg += yawRateDps * dt;
}

// Bridge.call("imu_zero"): set the current heading to 0.
int imuZero() {
  yawDeg = 0;
  return imuState;
}

// Bridge.call("imu_calibrate"): redo bias + gravity (keep the dog still for 2 s).
int imuCalibrate() {
  if (imuState != IMU_NONE) startCalibration();
  return imuState;
}

// ---------------- LED matrix ----------------

Arduino_LED_Matrix matrix;
const int MATRIX_W = 13;
const int CHAR_W = 5;                 // Font_5x7 advance
const unsigned long SCROLL_STEP_MS = 90;
String ledText = "";
int ledX = 0;
int ledWidth = 0;
bool ledScrolling = false;
unsigned long ledNextMs = 0;

void ledDraw(int x) {
  matrix.clear();
  matrix.beginText(x, 0, 255, 255, 255);
  matrix.print(ledText);
  matrix.endText();
}

// Bridge.call("led_text", text): show text (replaces whatever is showing).
int ledShow(String text) {
  ledText = text.substring(0, 60);
  ledWidth = ledText.length() * CHAR_W;
  if (ledText.length() == 0) {
    ledScrolling = false;
    matrix.clear();
  } else if (ledWidth <= MATRIX_W) {
    ledScrolling = false;
    ledDraw((MATRIX_W - ledWidth) / 2);
  } else {
    ledScrolling = true;
    ledX = MATRIX_W;
    ledNextMs = millis();
  }
  return 1;
}

void ledStep() {
  if (!ledScrolling || (long)(millis() - ledNextMs) < 0) return;
  ledNextMs += SCROLL_STEP_MS;
  if (ledX < -ledWidth) {
    ledScrolling = false;
    matrix.clear();
    return;
  }
  ledDraw(ledX);
  ledX--;
}

// ---------------- Bridge commands ----------------

// Bridge.call("arm", 1) to arm, Bridge.call("arm", 0) to disarm. Returns the new state.
int arm(int on) {
  stopMotors();
  armed = (on != 0);
  return armed ? 1 : 0;
}

// Bridge.call("set_drive", left, right), each -255..255 (capped at MAX_DUTY).
// Returns 1 if applied, 0 if ignored because the motors are disarmed.
int setDrive(int left, int right) {
  if (!armed) {
    stopMotors();
    return 0;
  }
  leftDuty = left;
  rightDuty = right;
  writeMotor(LEFT_A, LEFT_B, left);
  writeMotor(RIGHT_A, RIGHT_B, right);
  lastCommandMs = millis();
  driving = (left != 0 || right != 0);
  return 1;
}

// Bridge.call("stop"): zero both motors immediately (stays armed).
int stopCmd() {
  stopMotors();
  return 1;
}

// Bridge.call("ping"): answers with millis(), for checking the link.
int ping() {
  return (int)millis();
}

void setup() {
  stopMotors();
  Bridge.begin();
  Bridge.provide_safe("arm", arm);
  Bridge.provide_safe("set_drive", setDrive);
  Bridge.provide_safe("stop", stopCmd);
  Bridge.provide_safe("ping", ping);
  Bridge.provide_safe("imu_zero", imuZero);
  Bridge.provide_safe("imu_calibrate", imuCalibrate);
  Bridge.provide_safe("led_text", ledShow);

  matrix.begin();
  matrix.textFont(Font_5x7);
  matrix.clear();

  Wire.begin();
  Wire.setClock(400000);
}

void loop() {
  if (driving && millis() - lastCommandMs > WATCHDOG_MS) {
    stopMotors();
  }

  imuStep();
  ledStep();

  if (millis() - lastTelemetryMs >= TELEMETRY_PERIOD_MS) {
    lastTelemetryMs = millis();
    Bridge.notify("telemetry", yawDeg, yawRateDps, imuState, armed ? 1 : 0);
  }
}
