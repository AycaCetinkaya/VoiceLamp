# VoiceLamp
Offline voice-controlled lamp on ESP32-S3 using TinyML keyword spotting

EEE461 Final Project, Ayca Cetinkaya

## Files

- VoiceLamp/VoiceLamp.ino : my code for the lamp (C++, Arduino)
- The trained model is not included here because of the Edge Impulse license. It is an Arduino library exported from Edge Impulse (Ayca-project-1_inferencing), trained on Google Speech Commands.

## How to run

1. Train a keyword model (on, off, up, down) in Edge Impulse, export it as an Arduino library and add it to Documents/Arduino/libraries. If its name is different, change the include line in VoiceLamp.ino.
2. Install "esp32 by Espressif Systems" (3.3.10) from the Boards Manager.
3. Install Adafruit SSD1306 and Adafruit GFX Library from the Library Manager.
4. Open VoiceLamp.ino and choose the board "ESP32S3 Dev Module".
5. Settings: USB CDC On Boot = Enabled, Flash Size = 16MB, PSRAM = OPI PSRAM.
6. Upload.

## Pins

- Microphone INMP441: SCK 5, WS 6, SD 4, L/R to GND
- Display SSD1306: SDA 8, SCL 9
- LED: 2, with a 220 ohm resistor

Commands: on, off, up, down
