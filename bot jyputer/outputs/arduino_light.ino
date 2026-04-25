/*
  arduino_light.ino
  =================
  Receives single-byte commands over USB serial from fall_detector.py
  and drives a warning light (LED or relay).

  Commands:
    '1'  — fall detected  → turn light ON
    '0'  — all clear      → turn light OFF

  Wiring:
    - LED + 220Ω resistor between PIN 13 and GND   (built-in LED works for testing)
    - OR: relay module signal pin → PIN 13, relay switches the real lamp
*/

const int LIGHT_PIN    = 13;   // change to whichever pin your relay/LED is on
const int BAUD_RATE    = 9600;

// How long to keep the light on after a fall (ms).
// Safety net: light turns off automatically even if Python crashes.
const unsigned long AUTO_OFF_MS = 10000;  // 10 seconds

unsigned long lightOnAt = 0;
bool lightOn = false;

void setup() {
  pinMode(LIGHT_PIN, OUTPUT);
  digitalWrite(LIGHT_PIN, LOW);
  Serial.begin(BAUD_RATE);
}

void loop() {
  // ── Read command from Python ─────────────────────────────────────────
  if (Serial.available() > 0) {
    char cmd = Serial.read();

    if (cmd == '1') {
      digitalWrite(LIGHT_PIN, HIGH);
      lightOn   = true;
      lightOnAt = millis();
    } else if (cmd == '0') {
      digitalWrite(LIGHT_PIN, LOW);
      lightOn = false;
    }
  }

  // ── Auto-off safety: turn light off after AUTO_OFF_MS ────────────────
  if (lightOn && (millis() - lightOnAt >= AUTO_OFF_MS)) {
    digitalWrite(LIGHT_PIN, LOW);
    lightOn = false;
  }
}
