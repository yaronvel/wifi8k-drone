// WiFi sniffer for the toy drone (WIFI-UFO-xxxx, open network) on a plain ESP32.
// Listens in promiscuous mode on the drone's channel and sends every 802.11 frame that involves the drone's
// BSSID to the PC over USB serial (921600 baud). The PC side (real/ufo/ufo_sniff.py) writes a .pcap for
// Wireshark and prints the small UDP packets (commands) live.
//
// Why: the drone takes ONE WiFi client. With the remote's screen on, the red board holds that slot and the PC
// can't join, so the only way to see what the red board and the drone say to each other is to listen.
//
// Frames bigger than SNAP bytes (video) are cut to their first SNAP bytes; serial can't carry the full video.
// Serial framing (binary): A5 5A <type 1B> <len 2B LE> <data>
//   type 1 = frame:  <t_us 4B LE> <rssi 1B signed> <orig_len 2B LE> <frame bytes (maybe cut)>
//   type 2 = text line (status)
// Flash: arduino-cli compile --fqbn esp32:esp32:esp32 -u -p COMx real/ufo/sniffer/ufo_sniff
#include <WiFi.h>
#include "esp_wifi.h"

static const int SNAP = 200;          // bytes kept per frame (UDP control packets are ~9-30 bytes)
static uint8_t drone[6];
static volatile bool locked = false;
static int channel = 0;

struct Pkt { uint32_t t; int8_t rssi; uint16_t len; uint16_t cap; uint8_t d[SNAP]; };
static QueueHandle_t q;
static volatile uint32_t dropped = 0, seen = 0;

static void out(uint8_t type, const uint8_t *a, uint16_t n, const uint8_t *b = nullptr, uint16_t m = 0) {
  uint8_t h[5] = {0xA5, 0x5A, type, (uint8_t)((n + m) & 0xFF), (uint8_t)((n + m) >> 8)};
  Serial.write(h, 5); Serial.write(a, n); if (m) Serial.write(b, m);
}
static void text(const String &s) { out(2, (const uint8_t *)s.c_str(), s.length()); }

static void IRAM_ATTR rx(void *buf, wifi_promiscuous_pkt_type_t type) {
  if (!locked || (type != WIFI_PKT_DATA && type != WIFI_PKT_MGMT)) return;
  auto *p = (wifi_promiscuous_pkt_t *)buf;
  uint16_t len = p->rx_ctrl.sig_len;                 // includes the 4-byte FCS
  if (len < 24) return;
  const uint8_t *f = p->payload;
  // keep only frames to/from/through the drone: addr1, addr2 or addr3 == drone BSSID
  if (memcmp(f + 4, drone, 6) && memcmp(f + 10, drone, 6) && memcmp(f + 16, drone, 6)) return;
  // skip the drone's beacons (mgmt subtype 8): ~10 per second, no information
  if (type == WIFI_PKT_MGMT && ((f[0] >> 4) & 0xF) == 8) return;
  seen++;
  Pkt k; k.t = (uint32_t)esp_timer_get_time(); k.rssi = p->rx_ctrl.rssi; k.len = len;
  k.cap = len < SNAP ? len : SNAP; memcpy(k.d, f, k.cap);
  if (xQueueSendFromISR(q, &k, nullptr) != pdTRUE) dropped++;
}

static bool findDrone() {
  WiFi.mode(WIFI_STA); WiFi.disconnect();
  int n = WiFi.scanNetworks(false, true);
  for (int i = 0; i < n; i++) {
    if (WiFi.SSID(i).startsWith("WIFI-UFO") || WiFi.SSID(i).startsWith("FLOW-UFO")) {
      memcpy(drone, WiFi.BSSID(i), 6); channel = WiFi.channel(i);
      char b[120];
      snprintf(b, sizeof b, "drone %s bssid %02x:%02x:%02x:%02x:%02x:%02x channel %d rssi %d",
               WiFi.SSID(i).c_str(), drone[0], drone[1], drone[2], drone[3], drone[4], drone[5], channel, WiFi.RSSI(i));
      text(b);
      return true;
    }
  }
  text("drone not found (" + String(n) + " networks) - retrying");
  return false;
}

void setup() {
  Serial.begin(921600);
  Serial.setTxBufferSize(8192);
  q = xQueueCreate(48, sizeof(Pkt));
  delay(300);
  text("ufo_sniff start");
  while (!findDrone()) delay(1500);
  esp_wifi_set_promiscuous(false);
  wifi_promiscuous_filter_t flt = {.filter_mask = WIFI_PROMIS_FILTER_MASK_DATA | WIFI_PROMIS_FILTER_MASK_MGMT};
  esp_wifi_set_promiscuous_filter(&flt);
  esp_wifi_set_promiscuous_rx_cb(&rx);
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE);
  locked = true;
  text("listening on channel " + String(channel));
}

void loop() {
  static uint32_t last = 0;
  Pkt k;
  while (xQueueReceive(q, &k, 0) == pdTRUE) {
    uint8_t h[7] = {(uint8_t)k.t, (uint8_t)(k.t >> 8), (uint8_t)(k.t >> 16), (uint8_t)(k.t >> 24),
                    (uint8_t)k.rssi, (uint8_t)(k.len & 0xFF), (uint8_t)(k.len >> 8)};
    out(1, h, 7, k.d, k.cap);
  }
  if (millis() - last > 2000) {
    last = millis();
    text("stat seen " + String(seen) + " dropped " + String(dropped));
  }
  delay(1);
}
