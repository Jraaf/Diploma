/*
  esp32cam_stream.ino
  ====================
  Supports two compile-time modes — choose ONE by editing SOURCE_MODE below:

  ┌─────────────┬────────────────────────────────────────────────────────────┐
  │ SOURCE_MODE │ What this board does                                       │
  ├─────────────┼────────────────────────────────────────────────────────────┤
  │ MODE_ESP32CAM  │ AI-Thinker ESP32-CAM with OV2640 camera.                   │
  │             │  • Streams MJPEG  →  GET  /stream                          │
  │             │  • Receives alert →  POST /fall  (lights the bulb)         │
  │             │  • Use this when the ESP32-CAM IS the video source.        │
  ├─────────────┼────────────────────────────────────────────────────────────┤
  │ MODE_LIGHT_ONLY │ Any bare ESP32 (no camera module needed).                  │
  │             │  • No camera, no /stream endpoint.                         │
  │             │  • POST /fall  still lights the bulb.                      │
  │             │  • Use this when a laptop/webcam is the video source and   │
  │             │    you only need the WiFi-controlled warning light.         │
  └─────────────┴────────────────────────────────────────────────────────────┘

  Board (Arduino IDE):
    ESP32CAM    → AI-Thinker ESP32-CAM  (Board Manager: "esp32 by Espressif")
    LIGHT_ONLY  → ESP32 Dev Module      (same board package)

  Wiring — warning light:
    GPIO4  = onboard flash LED (active HIGH)  — good for testing
    GPIO12 = external relay signal pin        — for a real lamp
    Set LIGHT_PIN to whichever you use.
*/

// ── MODE SELECTION  ───────────────────────────────────────────────────────
//   Change the value below, then re-flash the board.
#define MODE_ESP32CAM   1
#define MODE_LIGHT_ONLY 2

#define SOURCE_MODE  MODE_ESP32CAM   // <-- set to MODE_LIGHT_ONLY for laptop/webcam source
// ─────────────────────────────────────────────────────────────────────────

#if SOURCE_MODE == MODE_ESP32CAM
  #include "esp_camera.h"
#endif
#include <WiFi.h>
#include "esp_http_server.h"

// ── WiFi credentials ──────────────────────────────────────────────────────
const char* WIFI_SSID = "YOUR_SSID";
const char* WIFI_PASS = "YOUR_PASSWORD";

// ── Light GPIO ────────────────────────────────────────────────────────────
//   GPIO4  = onboard flash LED  (swap to 12 for external relay)
const int          LIGHT_PIN    = 4;
const unsigned long LIGHT_ON_MS = 10000;   // auto-off after 10 s

volatile bool g_fallSignal = false;
unsigned long g_lightOnAt  = 0;
bool          g_lightOn    = false;

// ─────────────────────────────────────────────────────────────────────────
// Camera section — compiled only in MODE_ESP32CAM
// ─────────────────────────────────────────────────────────────────────────
#if SOURCE_MODE == MODE_ESP32CAM

// AI-Thinker ESP32-CAM pin map
#define PWDN_GPIO_NUM  32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM   0
#define SIOD_GPIO_NUM  26
#define SIOC_GPIO_NUM  27
#define Y9_GPIO_NUM    35
#define Y8_GPIO_NUM    34
#define Y7_GPIO_NUM    39
#define Y6_GPIO_NUM    36
#define Y5_GPIO_NUM    21
#define Y4_GPIO_NUM    19
#define Y3_GPIO_NUM    18
#define Y2_GPIO_NUM     5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM  23
#define PCLK_GPIO_NUM  22

// GET /stream  →  MJPEG stream (fall_detector.py reads this as --source)
static esp_err_t stream_handler(httpd_req_t* req) {
    camera_fb_t* fb  = NULL;
    esp_err_t    res = ESP_OK;

    httpd_resp_set_type(req, "multipart/x-mixed-replace; boundary=frame");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    while (true) {
        fb = esp_camera_fb_get();
        if (!fb) { res = ESP_FAIL; break; }

        char hdr[80];
        size_t hlen = snprintf(hdr, sizeof(hdr),
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
            (uint32_t)fb->len);

        res = httpd_resp_send_chunk(req, hdr, hlen);
        if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
        if (res == ESP_OK) res = httpd_resp_send_chunk(req, "\r\n", 2);

        esp_camera_fb_return(fb);
        if (res != ESP_OK) break;
    }
    return res;
}

static bool initCamera() {
    camera_config_t config;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer   = LEDC_TIMER_0;
    config.pin_d0       = Y2_GPIO_NUM;
    config.pin_d1       = Y3_GPIO_NUM;
    config.pin_d2       = Y4_GPIO_NUM;
    config.pin_d3       = Y5_GPIO_NUM;
    config.pin_d4       = Y6_GPIO_NUM;
    config.pin_d5       = Y7_GPIO_NUM;
    config.pin_d6       = Y8_GPIO_NUM;
    config.pin_d7       = Y9_GPIO_NUM;
    config.pin_xclk     = XCLK_GPIO_NUM;
    config.pin_pclk     = PCLK_GPIO_NUM;
    config.pin_vsync    = VSYNC_GPIO_NUM;
    config.pin_href     = HREF_GPIO_NUM;
    config.pin_sscb_sda = SIOD_GPIO_NUM;
    config.pin_sscb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn     = PWDN_GPIO_NUM;
    config.pin_reset    = RESET_GPIO_NUM;
    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_JPEG;
    config.frame_size   = FRAMESIZE_VGA;   // 640×480; drop to QVGA if choppy
    config.jpeg_quality = 12;              // 0=best, 63=worst
    config.fb_count     = 2;

    return (esp_camera_init(&config) == ESP_OK);
}

#endif // MODE_ESP32CAM

// ─────────────────────────────────────────────────────────────────────────
// HTTP handlers — shared by both modes
// ─────────────────────────────────────────────────────────────────────────

// POST /fall  →  fall_detector.py calls this when a fall is detected
static esp_err_t fall_handler(httpd_req_t* req) {
    g_fallSignal = true;    // handled safely in loop()
    httpd_resp_send(req, "OK", 2);
    return ESP_OK;
}

// GET /status  →  simple health-check
static esp_err_t status_handler(httpd_req_t* req) {
#if SOURCE_MODE == MODE_ESP32CAM
    httpd_resp_send(req, "mode=esp32cam", HTTPD_RESP_USE_STRLEN);
#else
    httpd_resp_send(req, "mode=light_only", HTTPD_RESP_USE_STRLEN);
#endif
    return ESP_OK;
}

// ── Start HTTP server ─────────────────────────────────────────────────────
void startServer() {
    httpd_handle_t server = NULL;
    httpd_config_t cfg    = HTTPD_DEFAULT_CONFIG();
    cfg.server_port       = 80;

    if (httpd_start(&server, &cfg) != ESP_OK) {
        Serial.println("HTTP server start FAILED");
        return;
    }

#if SOURCE_MODE == MODE_ESP32CAM
    httpd_uri_t u_stream = { "/stream", HTTP_GET,  stream_handler, NULL };
    httpd_register_uri_handler(server, &u_stream);
    Serial.printf("Video stream:  http://%s/stream\n", WiFi.localIP().toString().c_str());
#endif

    httpd_uri_t u_fall   = { "/fall",   HTTP_POST, fall_handler,   NULL };
    httpd_uri_t u_status = { "/status", HTTP_GET,  status_handler, NULL };
    httpd_register_uri_handler(server, &u_fall);
    httpd_register_uri_handler(server, &u_status);

    Serial.printf("Fall endpoint: http://%s/fall\n",   WiFi.localIP().toString().c_str());
    Serial.printf("Health check:  http://%s/status\n", WiFi.localIP().toString().c_str());
}

// ─────────────────────────────────────────────────────────────────────────
// Setup
// ─────────────────────────────────────────────────────────────────────────
void setup() {
    Serial.begin(115200);

    pinMode(LIGHT_PIN, OUTPUT);
    digitalWrite(LIGHT_PIN, LOW);

#if SOURCE_MODE == MODE_ESP32CAM
    Serial.println("[MODE] ESP32-CAM — camera + light");
    if (!initCamera()) {
        Serial.println("Camera init FAILED — halting");
        while (true) { delay(1000); }   // blink or halt; never reach server
    }
    Serial.println("Camera OK");
#else
    Serial.println("[MODE] LIGHT ONLY — no camera, WiFi light controller");
    Serial.println("Use --source 0 (or a webcam URL) in fall_detector.py");
#endif

    // WiFi
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.print("Connecting to WiFi");
    while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
    Serial.println();
    Serial.printf("IP: %s\n", WiFi.localIP().toString().c_str());

    startServer();
}

// ─────────────────────────────────────────────────────────────────────────
// Loop — only manages the light; HTTP runs on its own FreeRTOS task
// ─────────────────────────────────────────────────────────────────────────
void loop() {
    if (g_fallSignal) {
        g_fallSignal = false;
        digitalWrite(LIGHT_PIN, HIGH);
        g_lightOn   = true;
        g_lightOnAt = millis();
        Serial.println("FALL detected — light ON");
    }

    if (g_lightOn && (millis() - g_lightOnAt >= LIGHT_ON_MS)) {
        digitalWrite(LIGHT_PIN, LOW);
        g_lightOn = false;
        Serial.println("Light auto-off");
    }

    delay(10);   // yield to FreeRTOS scheduler
}
