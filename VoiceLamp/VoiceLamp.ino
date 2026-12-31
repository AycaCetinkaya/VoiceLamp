// VoiceLamp - EEE461
// Ayca Cetinkaya
// Voice controlled lamp on ESP32-S3
// Commands: on, off, up, down

#define EIDSP_QUANTIZE_FILTERBANK 0
#include <Ayca-project-1_inferencing.h>
#include <ESP_I2S.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "esp_timer.h"

// Settings
// 1: RGB LED on the board also shows the level
#define USE_ONBOARD_RGB 1

const int PIN_I2S_SCK = 5;
const int PIN_I2S_WS  = 6;
const int PIN_I2S_SD  = 4;
const int PIN_SDA     = 8;
const int PIN_SCL     = 9;
const int PIN_LED     = 2;

const float    THRESHOLD   = 0.60f;  // minimum average score
const int      AVG_N       = 2;      // results to average
const int      AVG_MAX     = 3;
const uint32_t COOLDOWN_MS = 1000;   // wait after a command
const int      MIC_SHIFT   = 15;     // 32 bit to 16 bit

const uint8_t  LEVEL_PCT[3] = {5, 25, 100};   // brightness in percent
const uint32_t FADE_MS      = 200;
const uint32_t PWM_FREQ     = 5000;
const uint8_t  PWM_BITS     = 10;
const int      DUTY_MAX     = (1 << PWM_BITS) - 1;
const int      RGB_MAX      = 80;             // max value for the board LED

// Types and shared data
enum Command { CMD_ON, CMD_OFF, CMD_UP, CMD_DOWN, CMD_COUNT };
const char *CMD_NAME[CMD_COUNT] = {"on", "off", "up", "down"};

struct CommandMsg {
  Command cmd;
  float score;
  float proc_ms;
  bool from_serial;
};

static I2SClass i2s;
static Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static bool oledOk = false;

static QueueHandle_t cmdQueue;
static TaskHandle_t inferTaskHandle;

// one buffer fills while the model uses the other
static int16_t *audioBuf[2];
static volatile int readyIdx = 0;
static volatile bool bufReady = false;

// statistics
static volatile float    lastProcMs = 0;
static volatile float    maxProcMs = 0;
static volatile uint32_t sliceCount = 0;
static volatile uint32_t overruns = 0;
static volatile double   sumProcMs = 0;
static volatile bool     inCooldown = false;

// can be changed from the Serial Monitor
static volatile float    threshold = THRESHOLD;
static volatile int      avgN = AVG_N;
static volatile int      micShift = MIC_SHIFT;
static volatile bool     micDebug = false;

static int labelIndex[CMD_COUNT];

// Audio
static void audio_task(void *arg) {
  const size_t CHUNK = 256;
  static int32_t raw[CHUNK];
  int cur = 0;
  size_t fill = 0;

  while (true) {
    size_t n = i2s.readBytes((char *)raw, sizeof(raw)) / sizeof(int32_t);
    for (size_t i = 0; i < n; i++) {
      int32_t s = raw[i] >> micShift;
      if (s > 32767) s = 32767;
      if (s < -32768) s = -32768;
      audioBuf[cur][fill++] = (int16_t)s;

      if (fill >= EI_CLASSIFIER_SLICE_SIZE) {
        fill = 0;
        if (bufReady) {
          // model is not ready, skip this part
          overruns = overruns + 1;
        } else {
          readyIdx = cur;
          bufReady = true;
          cur ^= 1;
          xTaskNotifyGive(inferTaskHandle);
        }
      }
    }
  }
}

static int get_audio(size_t offset, size_t length, float *out) {
  numpy::int16_to_float(&audioBuf[readyIdx][offset], out, length);
  return 0;
}

// sound level for the "mic" command
static void slice_level(int *rmsOut, int *peakOut) {
  const int16_t *b = audioBuf[readyIdx];
  int64_t sum = 0;
  for (int i = 0; i < EI_CLASSIFIER_SLICE_SIZE; i++) sum += b[i];
  int mean = (int)(sum / EI_CLASSIFIER_SLICE_SIZE);
  int64_t sq = 0;
  int peak = 0;
  for (int i = 0; i < EI_CLASSIFIER_SLICE_SIZE; i++) {
    int v = b[i] - mean;
    sq += (int64_t)v * v;
    if (abs(v) > peak) peak = abs(v);
  }
  *rmsOut = (int)sqrtf((float)sq / EI_CLASSIFIER_SLICE_SIZE);
  *peakOut = peak;
}

// Inference and decision
static void infer_task(void *arg) {
  float history[AVG_MAX][CMD_COUNT] = {};
  int histCount = 0, histPos = 0, curN = AVG_N;
  int warmup = EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW;  // wait for the first full window
  uint32_t cooldownUntil = 0;

  while (true) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_SLICE_SIZE;
    signal.get_data = &get_audio;
    ei_impulse_result_t result = {0};

    int64_t t0 = esp_timer_get_time();
    EI_IMPULSE_ERROR err = run_classifier_continuous(&signal, &result, false);
    int64_t t1 = esp_timer_get_time();
    int rms = 0, peak = 0;
    if (micDebug) slice_level(&rms, &peak);
    bufReady = false;

    if (err != EI_IMPULSE_OK) {
      Serial.printf("# model error %d\n", err);
      continue;
    }

    float procMs = (t1 - t0) / 1000.0f;
    lastProcMs = procMs;
    if (procMs > maxProcMs) maxProcMs = procMs;
    sumProcMs = sumProcMs + procMs;
    sliceCount = sliceCount + 1;

    if (warmup > 0) { warmup--; continue; }

    if (micDebug) {
      Serial.printf("# rms %5d peak %5d |", rms, peak);
      for (int i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.printf(" %s %.2f", ei_classifier_inferencing_categories[i], result.classification[i].value);
      }
      Serial.println();
    }

    if (curN != avgN) {
      curN = avgN;
      memset(history, 0, sizeof(history));
      histCount = 0;
      histPos = 0;
    }

    uint32_t now = millis();
    inCooldown = (now < cooldownUntil);
    if (inCooldown) continue;

    // save the scores of the four commands
    for (int c = 0; c < CMD_COUNT; c++) {
      history[histPos][c] = result.classification[labelIndex[c]].value;
    }
    histPos = (histPos + 1) % curN;
    if (histCount < curN) histCount++;

    // find the command with the highest average
    int best = -1;
    float bestAvg = 0;
    for (int c = 0; c < CMD_COUNT; c++) {
      float sum = 0;
      for (int k = 0; k < histCount; k++) sum += history[k][c];
      float avg = sum / curN;
      if (avg > bestAvg) { bestAvg = avg; best = c; }
    }

    if (best >= 0 && bestAvg >= threshold) {
      CommandMsg msg = {(Command)best, bestAvg, procMs, false};
      xQueueSend(cmdQueue, &msg, 0);
      cooldownUntil = now + COOLDOWN_MS;
      memset(history, 0, sizeof(history));
      histCount = 0;
      histPos = 0;
    }
  }
}

// Lamp, LED and display
static void led_write(int duty) {
#if USE_ONBOARD_RGB
  uint8_t v = (uint8_t)((duty * (long)RGB_MAX) / DUTY_MAX);
  rgbLedWrite(RGB_BUILTIN, v, v, v);
#endif
  ledcWrite(PIN_LED, duty);
}

static int level_to_duty(int level) {
  if (level < 0) return 0;
  return (LEVEL_PCT[level] * DUTY_MAX) / 100;
}

// returns true if the lamp changed
static bool apply_command(Command cmd, int &level) {
  int old = level;
  switch (cmd) {
    case CMD_ON:   if (level < 0) level = 1; break;              // medium
    case CMD_OFF:  level = -1; break;
    case CMD_UP:   if (level >= 0 && level < 2) level++; break;
    case CMD_DOWN: if (level > 0) level--; break;
    default: break;
  }
  return level != old;
}

static void draw_display(const char *lastCmd, float lastScore, int level) {
  if (!oledOk) return;
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(0, 0);
  oled.println("VoiceLamp");
  oled.printf("Command: %s", lastCmd);
  if (lastScore > 0) oled.printf(" (%.2f)", lastScore);
  oled.println();
  if (level < 0) oled.println("Level: OFF");
  else oled.printf("Level: %d/3 (%d%%)\n", level + 1, LEVEL_PCT[level]);
  oled.printf("Process: %.1f ms\n", (float)lastProcMs);
  oled.println(inCooldown ? "Status: waiting" : "Status: listening");
  oled.display();
}

static void output_task(void *arg) {
  int level = -1;
  int duty = 0, target = 0;
  float step = 0, dutyF = 0;
  const char *lastCmd = "-";
  float lastScore = 0;
  uint32_t lastDraw = 0;

  led_write(0);
  draw_display(lastCmd, lastScore, level);

  while (true) {
    CommandMsg msg;
    if (xQueueReceive(cmdQueue, &msg, pdMS_TO_TICKS(10)) == pdTRUE) {
      bool changed = apply_command(msg.cmd, level);
      lastCmd = CMD_NAME[msg.cmd];
      lastScore = msg.score;
      target = level_to_duty(level);
      step = (float)abs(target - duty) / (FADE_MS / 10);
      // log line
      Serial.printf("%lu,%s,%s,%.2f,%.1f,%d,%d\n", millis(), msg.from_serial ? "serial" : "mic",
                    lastCmd, msg.score, msg.proc_ms, level + 1, changed ? 1 : 0);
      draw_display(lastCmd, lastScore, level);
      lastDraw = millis();
    }

    // fade in 10 ms steps
    if (duty != target) {
      if (dutyF < target) dutyF = min((float)target, dutyF + step);
      else dutyF = max((float)target, dutyF - step);
      duty = (int)dutyF;
      led_write(duty);
    }

    if (millis() - lastDraw > 500) {
      draw_display(lastCmd, lastScore, level);
      lastDraw = millis();
    }
  }
}

// Setup and loop
static void find_labels() {
  for (int c = 0; c < CMD_COUNT; c++) {
    labelIndex[c] = -1;
    for (int i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
      if (strcmp(ei_classifier_inferencing_categories[i], CMD_NAME[c]) == 0) labelIndex[c] = i;
    }
    if (labelIndex[c] < 0) Serial.printf("# label not found: %s\n", CMD_NAME[c]);
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("# VoiceLamp starting");
  Serial.println("time_ms,source,command,score,proc_ms,level,changed");

  ledcAttach(PIN_LED, PWM_FREQ, PWM_BITS);

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  if (!oledOk) Serial.println("# OLED not found, continuing without display");

  find_labels();
  run_classifier_init();

  audioBuf[0] = (int16_t *)malloc(EI_CLASSIFIER_SLICE_SIZE * sizeof(int16_t));
  audioBuf[1] = (int16_t *)malloc(EI_CLASSIFIER_SLICE_SIZE * sizeof(int16_t));
  if (!audioBuf[0] || !audioBuf[1]) {
    Serial.println("# ERROR: no memory for audio buffers");
    while (true) delay(1000);
  }

  i2s.setPins(PIN_I2S_SCK, PIN_I2S_WS, -1, PIN_I2S_SD);
  if (!i2s.begin(I2S_MODE_STD, EI_CLASSIFIER_FREQUENCY, I2S_DATA_BIT_WIDTH_32BIT,
                 I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.println("# ERROR: I2S microphone could not start");
  }

  cmdQueue = xQueueCreate(4, sizeof(CommandMsg));
  xTaskCreatePinnedToCore(output_task, "output", 4096, NULL, 3, NULL, 0);
  xTaskCreatePinnedToCore(infer_task, "infer", 16384, NULL, 5, &inferTaskHandle, 1);
  xTaskCreatePinnedToCore(audio_task, "audio", 4096, NULL, 10, NULL, 0);

  Serial.printf("# slice %d ms, threshold %.2f, average of %d\n",
                EI_CLASSIFIER_SLICE_SIZE / 16, THRESHOLD, AVG_N);
  Serial.println("# type on / off / up / down to test, stat for statistics, mic for sound level");
}

void loop() {
  static String line;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') {
      line.trim();
      line.toLowerCase();
      if (line == "stat") {
        float avg = sliceCount ? sumProcMs / sliceCount : 0;
        Serial.printf("# slices %lu, avg %.1f ms, max %.1f ms, overruns %lu, free heap %lu\n",
                      sliceCount, avg, (float)maxProcMs, overruns, ESP.getFreeHeap());
      } else if (line == "mic") {
        micDebug = !micDebug;
      } else if (line.startsWith("th ")) {
        threshold = constrain(line.substring(3).toFloat(), 0.3f, 0.99f);
        Serial.printf("# threshold %.2f\n", (float)threshold);
      } else if (line.startsWith("avg ")) {
        avgN = constrain((int)line.substring(4).toInt(), 1, AVG_MAX);
        Serial.printf("# average of %d\n", (int)avgN);
      } else if (line.startsWith("gain ")) {
        micShift = constrain((int)line.substring(5).toInt(), 9, 16);
        Serial.printf("# mic shift %d (smaller = louder)\n", (int)micShift);
      } else {
        for (int c = 0; c < CMD_COUNT; c++) {
          if (line == CMD_NAME[c]) {
            CommandMsg msg = {(Command)c, 1.0f, 0, true};
            xQueueSend(cmdQueue, &msg, 0);
          }
        }
      }
      line = "";
    } else {
      line += ch;
    }
  }
  delay(20);
}
