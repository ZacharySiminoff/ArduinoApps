// Finger-count lock: microcontroller side.
//
// Button: between D2 and GND (internal pull-up, so no resistor needed).
//         Each press is sent to Python, which decides what it means
//         (start / restart code entry while locked, lock while unlocked).
// Motor:  D3 goes HIGH for a short pulse when Python asks (to open, and again
//         to lock). D3 is a 3.3 V logic pin with very little current: drive the
//         motor through a transistor / MOSFET or a motor driver board, never
//         straight from the pin.

#include <Arduino_RouterBridge.h>

const int BUTTON_PIN = 2;
const int MOTOR_PIN = 3;
const unsigned long DEBOUNCE_MS = 30;
const int MAX_PULSE_MS = 2000;   // safety limit on how long the motor can run

bool motorOn = false;
unsigned long motorStartMs = 0;
unsigned long motorPulseMs = 0;

int buttonStable = HIGH;          // HIGH = released (pull-up)
int buttonLastRead = HIGH;
unsigned long buttonChangedMs = 0;

// Called from Python: Bridge.call("pulse_motor", ms). Registered with
// provide_safe so it runs inside loop(), never in the middle of it.
void pulseMotor(int ms) {
  if (ms < 0) ms = 0;
  if (ms > MAX_PULSE_MS) ms = MAX_PULSE_MS;
  digitalWrite(MOTOR_PIN, HIGH);
  motorOn = true;
  motorStartMs = millis();
  motorPulseMs = ms;
}

// Called from Python: Bridge.call("ping"). Does nothing but answer, so the
// Python <-> microcontroller round trip can be timed without touching the motor.
int ping() {
  return (int)millis();
}

void setup() {
  pinMode(MOTOR_PIN, OUTPUT);
  digitalWrite(MOTOR_PIN, LOW);
  pinMode(BUTTON_PIN, INPUT_PULLUP);

  Bridge.begin();
  Bridge.provide_safe("pulse_motor", pulseMotor);
  Bridge.provide_safe("ping", ping);
}

void loop() {
  // Turn the motor off when its pulse is over (without blocking with delay()).
  if (motorOn && millis() - motorStartMs >= motorPulseMs) {
    digitalWrite(MOTOR_PIN, LOW);
    motorOn = false;
  }

  // Debounced button: report each press once, on the press (not the release).
  int reading = digitalRead(BUTTON_PIN);
  if (reading != buttonLastRead) {
    buttonLastRead = reading;
    buttonChangedMs = millis();
  }
  if (reading != buttonStable && millis() - buttonChangedMs >= DEBOUNCE_MS) {
    buttonStable = reading;
    if (buttonStable == LOW) {
      Bridge.notify("button_pressed");
    }
  }
}
