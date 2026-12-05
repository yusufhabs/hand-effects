import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"  # cegah layar hitam di MSMF

import math
import random
import sys
import threading
import time
import urllib.request
import ctypes

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ------------------------------------------------------------ pengaturan ---
DISPLAY_WIDTH = 700     # ukuran jendela (coba 1280 kalau mau lebih besar)
PROCESS_WIDTH = 640     # lebar gambar untuk deteksi tangan (makin kecil makin ringan)
HOLD_TIME = 0.14        # efek tetap aktif sebentar setelah gestur hilang
WIN = "Hand Effects"

# --- lokasi & unduhan otomatis model MediaPipe Tasks ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
HAND_MODEL_NAME = "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
SELFIE_MODEL_NAME = "selfie_segmenter.tflite"
SELFIE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)

HAND_CONNECTIONS = mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
HAND_LANDMARK_STYLE = mp_vision.drawing_styles.get_default_hand_landmarks_style()
HAND_CONNECTION_STYLE = mp_vision.drawing_styles.get_default_hand_connections_style()

# --- pengaturan efek love (ubah di sini kalau mau lebih ramai / sepi) ---
HEART_SPAWN_EVERY = 2    # hati muncul tiap N frame (makin besar = makin jarang)
HEART_MAX_PARTICLES = 110  # batas total partikel love di layar

TIPS = [4, 8, 12, 16, 20]
PIPS = [2, 6, 10, 14, 18]
FINGER_NAMES = ["Jempol", "Telunjuk", "Tengah", "Manis", "Kelingking"]
AUDIO_SR = 44100


# --------------------------------------------------------------- audio/lagu ---
def find_music_file():
    """Cari file lagu hand_effects.* di folder skrip, music/, atau Downloads."""
    base_name = os.path.splitext(os.path.basename(__file__))[0]
    exts = (".mp3", ".wav", ".m4a", ".wma", ".aac")
    search_dirs = [
        SCRIPT_DIR,
        os.path.join(SCRIPT_DIR, "music"),
        os.path.join(os.path.expanduser("~"), "Downloads"),
    ]
    for folder in search_dirs:
        for name in (base_name, "hand_effects"):
            for ext in exts:
                path = os.path.join(folder, name + ext)
                if os.path.isfile(path):
                    return path
    return None


class MciMusicPlayer:
    """Pemutar MP3/WAV bawaan Windows (winmm.dll) yang memutar lagu secara loop."""

    def __init__(self, path):
        self.path = path
        self.alias = f"he_bgm_{os.getpid()}"
        self.ready = False
        self.playing = False
        self.muted = False
        self._last_check = 0.0
        self._mci = None
        self._buf = None
        if path and sys.platform == "win32":
            try:
                self._mci = ctypes.windll.winmm.mciSendStringW
                self._buf = ctypes.create_unicode_buffer(256)
                rc = self._cmd(f'open "{path}" type mpegvideo alias {self.alias}')
                if rc == 0:
                    self._cmd(f"setaudio {self.alias} volume to 900")
                    self._cmd(f"play {self.alias} repeat")
                    self.ready = True
                    self.playing = True
            except Exception:
                self.ready = False

    def _cmd(self, command):
        if self._mci is None:
            return -1
        return self._mci(command, self._buf, 256, 0)

    def update(self, muted, now):
        if not self.ready:
            return
        if muted != self.muted:
            self.muted = muted
            if muted:
                self._cmd(f"setaudio {self.alias} volume to 0")
                self._cmd(f"pause {self.alias}")
                self.playing = False
            else:
                self._cmd(f"setaudio {self.alias} volume to 900")
                if self._cmd(f"resume {self.alias}") != 0:
                    self._cmd(f"play {self.alias} from 0 repeat")
                self.playing = True
            return

        if not muted and now - self._last_check >= 0.4:
            self._last_check = now
            if self._cmd(f"status {self.alias} mode") == 0 and self._buf.value != "playing":
                self._cmd(f"play {self.alias} from 0 repeat")
                self.playing = True

    def close(self):
        if self.ready:
            self._cmd(f"close {self.alias}")
            self.ready = False
            self.playing = False


def _synth_disco_fallback(bpm=128):
    beat = 60.0 / bpm
    bars = 4
    n = int(bars * 4 * beat * AUDIO_SR)
    t = np.arange(n, dtype=np.float32) / AUDIO_SR
    rng = np.random.default_rng(7)
    noise = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    beat_pos = (t / beat) % 1.0
    beat_idx = (t / beat).astype(np.int32) % 4
    bar_idx = ((t / beat) / 4).astype(np.int32) % bars

    kick = np.sin(2.0 * np.pi * (48.0 * beat_pos * beat + 6.0 * (1.0 - np.exp(-beat_pos * 16.0))))
    kick *= np.exp(-beat_pos * 14.0) * 0.50
    hat_pos = ((t / beat) + 0.5) % 1.0
    hat = np.diff(noise, prepend=0.0) * np.exp(-hat_pos * 24.0) * 0.12
    snare = noise * np.exp(-beat_pos * 18.0) * ((beat_idx == 1) | (beat_idx == 3)) * 0.20

    roots = [110.0, 87.31, 130.81, 98.00]
    sub_pos = (t / (beat / 2.0)) % 1.0
    sub_step = (t / (beat / 2.0)).astype(np.int32) % 2
    bass_freq = np.array([roots[b] for b in bar_idx], dtype=np.float32) * np.where(sub_step == 1, 2.0, 1.0)
    bp = np.cumsum(bass_freq / AUDIO_SR) * 2.0 * np.pi
    bass = (np.sin(bp) * 0.65 + np.sin(2.0 * bp) * 0.25) * np.exp(-sub_pos * 5.0) * 0.24

    arp = np.array([
        [220.0, 261.63, 329.63, 440.0],
        [174.61, 220.0, 261.63, 349.23],
        [261.63, 329.63, 392.00, 523.25],
        [196.00, 246.94, 293.66, 392.00],
    ], dtype=np.float32)
    step16 = (t / (beat / 4.0)).astype(np.int32) % 4
    step16_pos = (t / (beat / 4.0)) % 1.0
    lp = np.cumsum(arp[bar_idx, step16] / AUDIO_SR) * 2.0 * np.pi
    lead = (np.sin(lp) * 0.7 + np.sin(2.0 * lp) * 0.2) * np.exp(-step16_pos * 7.0) * 0.18

    mix = np.zeros((n, 2), dtype=np.float32)
    pan = 0.5 + 0.35 * np.sin(2.0 * np.pi * t / (beat * 2.0))
    center = kick + bass + snare
    mix[:, 0] = center + lead * (1.0 - pan * 0.6) + hat * 0.8
    mix[:, 1] = center + lead * (0.4 + pan * 0.6) + hat * 1.1
    return np.clip(mix, -0.85, 0.85).astype(np.float32)


class AudioEngine:
    """Memutar lagu secara loop terus-menerus (MP3/WAV atau fallback EDM sintesis)."""

    def __init__(self, music_path):
        self.music_path = music_path
        self.music_name = os.path.basename(music_path) if music_path else "Synth EDM"
        self.mci = MciMusicPlayer(music_path) if music_path else None
        self.muted = False
        self.stream = None
        self._loop = None
        self._pos = 0
        self._lock = threading.Lock()

        if self.mci is None or not self.mci.ready:
            self._loop = _synth_disco_fallback()
            try:
                self.stream = sd.OutputStream(
                    samplerate=AUDIO_SR,
                    channels=2,
                    dtype="float32",
                    blocksize=1024,
                    callback=self._callback,
                )
                self.stream.start()
            except Exception:
                self.stream = None

    def _callback(self, outdata, frames, _time_info, _status):
        if self.muted or self._loop is None:
            outdata.fill(0.0)
            return
        with self._lock:
            n = len(self._loop)
            end = self._pos + frames
            if end <= n:
                outdata[:] = self._loop[self._pos:end]
                self._pos = end % n
            else:
                first = n - self._pos
                outdata[:first] = self._loop[self._pos:]
                outdata[first:] = self._loop[:frames - first]
                self._pos = frames - first

    def update(self, now):
        if self.mci is not None and self.mci.ready:
            self.mci.update(self.muted, now)

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.mci is not None:
            self.mci.close()

# ---------------------------------------------------------------- kamera ---
BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("AUTO", cv2.CAP_ANY)]
FORMATS = [None, "MJPG", "YUY2"]
SIZES = [(640, 480), (1280, 720), (1920, 1080)]
MAX_INDEX = 6  # cek kamera index 0 sampai 5


def open_cam(index, b, f, s):
    """Buka kamera sesuai pilihan. Return cap atau None."""
    cap = cv2.VideoCapture(index, BACKENDS[b][1])
    if not cap.isOpened():
        cap.release()
        return None
    fourcc = FORMATS[f]
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZES[s][0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZES[s][1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # kurangi antrean frame
    return cap


def cfg_text(cfg):
    index, b, f, s = cfg
    fmt = FORMATS[f] or "default"
    return f"Kamera {index} | {BACKENDS[b][0]} | {fmt} | {SIZES[s][0]}x{SIZES[s][1]}"


def select_camera(current=None):
    """
    Jendela pilih kamera dengan preview langsung.
      n / p = kamera berikutnya / sebelumnya
      b     = ganti backend (MSMF / DSHOW / AUTO)
      f     = ganti format (default / MJPG / YUY2)
      r     = ganti resolusi
      ENTER = pakai kamera ini
      q     = keluar
    Return (cap, cfg) atau (None, None).
    """
    index, b, f, s = current if current else (0, 0, 0, 0)
    win = "Pilih Kamera"
    cap = None
    need_open = True

    while True:
        if need_open:
            if cap is not None:
                cap.release()
            cap = open_cam(index, b, f, s)
            need_open = False

        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                frame = None

        if frame is None:
            view = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(view, "Tidak ada gambar dari pengaturan ini",
                        (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            view = frame.copy()
            if view.shape[1] > 960:
                nh = int(view.shape[0] * 960 / view.shape[1])
                view = cv2.resize(view, (960, nh))

        vh, vw = view.shape[:2]
        cv2.rectangle(view, (0, 0), (vw, 62), (0, 0, 0), -1)
        cv2.putText(view, cfg_text((index, b, f, s)), (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(view, "n/p=kamera  b=backend  f=format  r=resolusi  ENTER=pakai  q=keluar",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, view)

        key = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            key = ord("q")

        if key in (13, 32):  # ENTER / SPASI
            if cap is not None and frame is not None:
                cv2.destroyWindow(win)
                cv2.waitKey(1)
                return cap, (index, b, f, s)
        elif key == ord("q"):
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            return None, None
        elif key == ord("n"):
            index = (index + 1) % MAX_INDEX
            need_open = True
        elif key == ord("p"):
            index = (index - 1) % MAX_INDEX
            need_open = True
        elif key == ord("b"):
            b = (b + 1) % len(BACKENDS)
            need_open = True
        elif key == ord("f"):
            f = (f + 1) % len(FORMATS)
            need_open = True
        elif key == ord("r"):
            s = (s + 1) % len(SIZES)
            need_open = True


# ---------------------------------------------------------------- deteksi ---
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_size(lm):
    return dist(lm[0], lm[9]) + 1e-6


def fingers_up(lm):
    """List 5 boolean: [jempol, telunjuk, tengah, manis, kelingking]."""
    up = [dist(lm[4], lm[17]) > dist(lm[3], lm[17])]
    for tip, pip in zip(TIPS[1:], PIPS[1:]):
        up.append(dist(lm[tip], lm[0]) > dist(lm[pip], lm[0]))
    return up


def is_thumb_down(lm, up):
    """Jempol ke bawah, 4 jari lain menekuk, jempol tidak menempel telunjuk."""
    size = hand_size(lm)
    others_folded = not any(up[1:])
    pointing_down = lm[4].y > lm[3].y > lm[2].y
    below_knuckle = lm[4].y > lm[5].y + 0.35 * size
    vertical = abs(lm[4].y - lm[2].y) > 1.0 * abs(lm[4].x - lm[2].x)
    not_touching_index = dist(lm[4], lm[8]) > 0.5 * size
    return (others_folded and pointing_down and below_knuckle
            and vertical and not_touching_index)


def is_finger_heart(lm, up):
    """Jempol & telunjuk saling menyentuh, 3 jari lain menekuk."""
    close = dist(lm[4], lm[8]) < 0.45 * hand_size(lm)
    return close and not (up[2] or up[3] or up[4])


def is_rock(lm, up):
    return up[1] and up[4] and not up[2] and not up[3]


def is_open_palm(lm, up):
    """Semua 5 jari terbuka (pesta kembang api)."""
    return all(up)


def two_hand_heart(hands):
    """Dua tangan membentuk hati: ujung jempol & telunjuk saling bertemu."""
    if len(hands) < 2:
        return None
    a, b = hands[0], hands[1]
    ref = (hand_size(a) + hand_size(b)) / 2
    if dist(a[4], b[4]) < 0.8 * ref and dist(a[8], b[8]) < 0.8 * ref:
        cx = (a[4].x + b[4].x + a[8].x + b[8].x) / 4
        cy = (a[4].y + b[4].y + a[8].y + b[8].y) / 4
        return cx, cy
    return None


# ------------------------------------------------------- efek: love imut ---
_t = np.linspace(0, 2 * math.pi, 48)
HEART_UNIT = np.stack([
    16 * np.sin(_t) ** 3,
    -(13 * np.cos(_t) - 5 * np.cos(2 * _t) - 2 * np.cos(3 * _t) - np.cos(4 * _t)),
], axis=1) / 16.0

# (warna isi, warna garis tepi) dalam BGR - warna pastel
PALETTE = [
    ((203, 182, 255), (140, 100, 230)),
    ((180, 140, 255), (120, 70, 220)),
    ((230, 190, 255), (170, 110, 230)),
    ((190, 205, 255), (120, 135, 235)),
    ((210, 170, 255), (150, 90, 225)),
]
DARK = (60, 30, 50)


def draw_cute_heart(img, cx, cy, size, fill, outline, face=True):
    if size < 2:
        return
    pts = (HEART_UNIT * size + np.array([cx, cy])).astype(np.int32)
    cv2.fillPoly(img, [pts], fill, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, outline, max(1, int(size / 9)), cv2.LINE_AA)
    # kilau di kiri atas
    cv2.ellipse(img, (int(cx - size * 0.5), int(cy - size * 0.35)),
                (max(1, int(size * 0.2)), max(1, int(size * 0.11))),
                -35, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
    if face and size >= 15:
        eye_r = max(1, int(size * 0.09))
        ey = int(cy + size * 0.08)
        for sx in (-1, 1):
            # pipi merona
            cv2.circle(img, (int(cx + sx * size * 0.55), int(cy + size * 0.30)),
                       max(1, int(size * 0.11)), (150, 150, 255), -1, cv2.LINE_AA)
            # mata
            ex = int(cx + sx * size * 0.32)
            cv2.circle(img, (ex, ey), eye_r, DARK, -1, cv2.LINE_AA)
            if size >= 24:
                cv2.circle(img, (ex - eye_r // 3, ey - eye_r // 3),
                           max(1, eye_r // 3), (255, 255, 255), -1, cv2.LINE_AA)
        # senyum
        cv2.ellipse(img, (int(cx), int(cy + size * 0.28)),
                    (max(1, int(size * 0.10)), max(1, int(size * 0.07))),
                    0, 0, 180, DARK, max(1, int(size / 18)), cv2.LINE_AA)


def draw_sparkle(img, cx, cy, s, color):
    k = 0.28
    pts = np.array([[cx, cy - s], [cx + s * k, cy - s * k], [cx + s, cy],
                    [cx + s * k, cy + s * k], [cx, cy + s], [cx - s * k, cy + s * k],
                    [cx - s, cy], [cx - s * k, cy - s * k]]).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


class Hearts:
    def __init__(self):
        self.particles = []
        self.intensity = 0.0
        self.was_active = False

    def spawn(self, cx, cy, count, scale, burst=False):
        for _ in range(count):
            fill, outline = random.choice(PALETTE)
            if burst:
                ang = random.uniform(0, 2 * math.pi)
                spd = random.uniform(2.5, 7.0) * scale
                vx, vy = math.cos(ang) * spd, math.sin(ang) * spd - 2.0 * scale
                size = random.uniform(10, 26) * scale
                life = random.randint(40, 75)
            else:
                vx = random.uniform(-1.6, 1.6) * scale
                vy = random.uniform(-4.8, -2.2) * scale
                size = random.uniform(9, 23) * scale
                life = random.randint(35, 70)
            self.particles.append({
                "kind": "heart" if random.random() < 0.65 else "spark",
                "x": cx + random.uniform(-70, 70) * scale,
                "y": cy + random.uniform(-70, 70) * scale,
                "vx": vx,
                "vy": vy,
                "size": size,
                "life": life,
                "phase": random.uniform(0, 6.28),
                "fill": fill,
                "outline": outline,
            })

    def update_draw(self, frame, big_points, scale, now, active=False):
        self.intensity += ((1.0 if active else 0.0) - self.intensity) * 0.14
        if self.intensity > 0.02:
            pink = np.full_like(frame, (205, 150, 255))
            frame[:] = cv2.addWeighted(frame, 1.0 - 0.16 * self.intensity,
                                       pink, 0.16 * self.intensity, 0)

        alive = []
        for p in self.particles:
            p["x"] += p["vx"] + math.sin(p["phase"]) * 1.4 * scale
            p["y"] += p["vy"]
            p["vx"] *= 0.98
            p["phase"] += 0.22
            p["life"] -= 1
            if p["life"] > 0:
                s = p["size"] * min(1.0, p["life"] / 20)
                if p["kind"] == "heart":
                    draw_cute_heart(frame, p["x"], p["y"], s, p["fill"], p["outline"])
                else:
                    twinkle = 0.6 + 0.4 * math.sin(p["phase"] * 2)
                    color = (255, 255, 255) if int(p["phase"]) % 2 == 0 else (150, 240, 255)
                    draw_sparkle(frame, p["x"], p["y"], s * 1.05 * twinkle, color)
                alive.append(p)
        self.particles = alive

        # hati besar berdenyut + cincin halo + bintang mengorbit di atas tangan
        for (bx, by) in big_points:
            pulse = 1 + 0.16 * math.sin(now * 10)
            size = 34 * scale * pulse
            cy = by - 72 * scale
            overlay = frame.copy()
            cv2.circle(overlay, (int(bx), int(cy)), int(62 * scale * pulse),
                       (210, 160, 255), -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
            draw_cute_heart(frame, bx, cy, size, (203, 182, 255), (140, 100, 230))
            for k in range(4):
                a = now * 3.2 + k * (math.pi / 2)
                sx = bx + math.cos(a) * 64 * scale
                sy = cy + math.sin(a) * 50 * scale
                if k % 2 == 0:
                    draw_sparkle(frame, sx, sy, 8.5 * scale, (255, 255, 255))
                else:
                    draw_cute_heart(frame, sx, sy, 10 * scale,
                                    (230, 190, 255), (170, 110, 230), face=False)


# ------------------------------------------------- efek: hujan + petir ------
class Rain:
    def __init__(self):
        self.drops = []
        self.splashes = []
        self.intensity = 0.0
        self.next_bolt = 0.0
        self.bolt = None
        self.bolt_time = -10.0
        self.was_active = False

    @staticmethod
    def jagged(x, y, steps, step_h, spread, drift=0):
        pts = [(int(x), int(y))]
        for _ in range(steps):
            x += random.randint(-spread, spread) + drift
            y += random.randint(int(step_h * 0.6), int(step_h * 1.2))
            pts.append((int(x), int(y)))
        return pts

    def make_bolt(self, w, h):
        main = self.jagged(random.randint(int(w * 0.1), int(w * 0.9)), 0,
                           random.randint(6, 9), h / 8, max(2, int(w * 0.05)))
        paths = [main]
        for _ in range(3):
            i = random.randint(2, len(main) - 2)
            bx, by = main[i]
            paths.append(self.jagged(bx, by, random.randint(2, 4), h / 12,
                                     max(2, int(w * 0.04)),
                                     random.choice([-1, 1]) * int(w * 0.03)))
        return paths

    def update_draw(self, frame, active, power, now, on_thunder=None):
        h, w = frame.shape[:2]
        S = w / 640.0
        self.intensity += ((1.0 if active else 0.0) - self.intensity) * 0.12

        if active:
            if not self.was_active:
                self.next_bolt = now + random.uniform(0.25, 0.65)
            for _ in range(16 * power):
                self.drops.append([
                    random.randint(0, w), -20,
                    random.uniform(18, 36) * S,
                    random.uniform(16, 38) * S,
                    random.random() < 0.35,  # lapisan depan lebih tebal
                ])
            if now >= self.next_bolt:
                self.bolt = self.make_bolt(w, h)
                self.bolt_time = now
                self.next_bolt = now + random.uniform(0.65, 1.8) / power
                if on_thunder is not None:
                    on_thunder()
        self.was_active = active

        # langit menggelap kebiruan + awan mendung di atas
        if self.intensity > 0.02:
            tint = np.full_like(frame, (55, 32, 12))
            frame = cv2.addWeighted(frame, 1 - 0.50 * self.intensity,
                                    tint, 0.50 * self.intensity, 0)
            cloud_h = max(24, int(h * 0.18))
            cloud_layer = frame[:cloud_h].copy()
            for ci in range(7):
                cx = int((ci + 0.3 * math.sin(now * 0.6 + ci)) * w / 6)
                cy = int(cloud_h * (0.25 + 0.15 * (ci % 2)))
                cv2.ellipse(cloud_layer, (cx, cy), (int(95 * S), int(38 * S)),
                            0, 0, 360, (42, 34, 30), -1, cv2.LINE_AA)
            frame[:cloud_h] = cv2.addWeighted(frame[:cloud_h], 1 - 0.65 * self.intensity,
                                              cloud_layer, 0.65 * self.intensity, 0)

        # tetes hujan & cipratan air
        alive = []
        for d in self.drops:
            x, y, speed, length, front = d
            color = (255, 225, 185) if front else (225, 185, 140)
            thick = max(1, int((2.5 if front else 1.2) * S))
            cv2.line(frame, (int(x), int(y)), (int(x - 3.5 * S), int(y + length)),
                     color, thick, cv2.LINE_AA)
            d[0] -= 2.2 * S
            d[1] += speed
            if d[1] >= h - random.randint(4, 24) and front and len(self.splashes) < 30:
                self.splashes.append([d[0], h - random.randint(4, 18), 1.0])
            elif d[1] < h + 40:
                alive.append(d)
        self.drops = alive

        alive_sp = []
        for sp in self.splashes:
            sx, sy, life = sp
            r = int((1.2 - life) * 14 * S) + 2
            cv2.ellipse(frame, (int(sx), int(sy)), (r, max(1, r // 3)),
                        0, 180, 360, (240, 220, 195), 1, cv2.LINE_AA)
            sp[2] -= 0.14
            if sp[2] > 0:
                alive_sp.append(sp)
        self.splashes = alive_sp

        # petir
        age = now - self.bolt_time
        if self.bolt is not None and age < 0.38:
            if age < 0.22 and not (0.09 < age < 0.12):  # sedikit berkedip
                layer = np.zeros_like(frame)
                for idx, pts in enumerate(self.bolt):
                    k = 1.0 if idx == 0 else 0.55
                    arr = np.array(pts, np.int32).reshape(-1, 1, 2)
                    cv2.polylines(layer, [arr], False, (220, 130, 50),
                                  max(1, int(13 * S * k)), cv2.LINE_AA)
                    cv2.polylines(layer, [arr], False, (255, 210, 145),
                                  max(1, int(5 * S * k)), cv2.LINE_AA)
                    cv2.polylines(layer, [arr], False, (255, 255, 255),
                                  max(1, int(2 * S * k)), cv2.LINE_AA)
                frame = cv2.add(frame, layer)
            flash = (0.62 * max(0.0, 1 - age / 0.38)
                     + 0.28 * max(0.0, 1 - abs(age - 0.13) / 0.06))
            if flash > 0.01:
                frame = cv2.addWeighted(frame, 1 - flash,
                                        np.full_like(frame, (255, 245, 235)), flash, 0)
        return frame


# ----------------------------------------- efek: disko + laser + bola disko --
LASER_COLORS = [(0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
CONFETTI_COLORS = [
    (60, 80, 255), (0, 230, 255), (80, 255, 120),
    (255, 220, 0), (255, 80, 220), (255, 255, 255),
]


class Disco:
    def __init__(self):
        self.intensity = 0.0
        self.confetti = []

    @staticmethod
    def hue_color(hue):
        bgr = cv2.cvtColor(np.uint8([[[int(hue) % 180, 255, 255]]]),
                           cv2.COLOR_HSV2BGR)[0][0]
        return tuple(int(c) for c in bgr)

    @staticmethod
    def glow(img, sigma):
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)))
        small = cv2.GaussianBlur(small, (0, 0), sigma)
        return cv2.resize(small, (w, h))

    def draw_disco_ball(self, img, w, t, beat_pulse, S):
        cx = w // 2
        r = int((34 + 3 * beat_pulse) * S)
        cy = int(48 * S)
        # tali gantungan bola disko
        cv2.line(img, (cx, 0), (cx, cy - r), (200, 200, 220), max(1, int(2 * S)))
        # aura cahaya di belakang bola
        cv2.circle(img, (cx, cy), int(r * 1.35), (160, 120, 200), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, (70, 70, 85), -1, cv2.LINE_AA)
        # ubin kaca berputar
        rows = 6
        spin = t * 2.2
        for ri in range(-rows + 1, rows):
            lat = ri / rows
            y_off = lat * r
            half_w = math.sqrt(max(0.0, 1.0 - lat * lat)) * r
            tile_h = max(2, int(r / rows))
            cols = 8
            for ci in range(cols):
                phase = (ci / cols + spin * 0.25) % 1.0
                ang = (phase - 0.5) * math.pi
                x_off = math.sin(ang) * half_w
                w_tile = max(2, int(math.cos(ang) * (half_w * 0.32)))
                if math.cos(ang) <= 0.1:
                    continue
                shimmer = 0.5 + 0.5 * math.sin(t * 7 + ri * 1.9 + ci * 2.3)
                if shimmer > 0.72:
                    col = (255, 255, 255)
                else:
                    col = self.hue_color(t * 60 + ri * 22 + ci * 30)
                pt1 = (int(cx + x_off - w_tile), int(cy + y_off - tile_h // 2))
                pt2 = (int(cx + x_off + w_tile), int(cy + y_off + tile_h // 2))
                cv2.rectangle(img, pt1, pt2, col, -1)
        cv2.circle(img, (cx, cy), r, (240, 240, 255), max(1, int(1.5 * S)), cv2.LINE_AA)
        # kilau silang di bola disko
        draw_sparkle(img, cx - r * 0.35, cy - r * 0.3, 9 * S * (0.7 + 0.5 * beat_pulse), (255, 255, 255))

    def draw_equalizer(self, img, w, h, t, beat_pulse, S):
        bars = 24
        margin = int(20 * S)
        usable = max(100, w - 2 * margin)
        step = usable / bars
        bar_w = max(4, int(step * 0.65))
        base_y = h - int(55 * S)
        for i in range(bars):
            wave = 0.5 + 0.5 * math.sin(t * 9.0 + i * 0.55)
            amp = (0.25 + 0.75 * wave) * (0.65 + 0.55 * beat_pulse)
            bh = int(amp * 52 * S)
            x = int(margin + i * step)
            col = self.hue_color(i * 7 + t * 50)
            cv2.rectangle(img, (x, base_y - bh), (x + bar_w, base_y), col, -1)
            cv2.rectangle(img, (x, base_y - bh - int(4 * S)),
                          (x + bar_w, base_y - bh - int(2 * S)), (255, 255, 255), -1)

    def draw_lasers(self, img, w, h, t, power, S):
        emitters = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.0)]
        if power >= 2:
            emitters += [(0.25, 0.0), (0.75, 0.0)]  # 2 tangan = laser lebih banyak
        cx, cy = w / 2, h * 0.6
        length = 2 * math.hypot(w, h)
        for ei, (ex, ey) in enumerate(emitters):
            ox, oy = ex * w, ey * h
            color = LASER_COLORS[ei % len(LASER_COLORS)]
            dim = tuple(int(c * 0.35) for c in color)
            base = math.atan2(cy - oy, cx - ox)
            for k in range(6):
                ang = base + math.radians(60) * math.sin(t * 2.1 + k * 0.85 + ei * 1.3)
                p0 = (int(ox), int(oy))
                p1 = (int(ox + math.cos(ang) * length), int(oy + math.sin(ang) * length))
                cv2.line(img, p0, p1, dim, max(1, int(8 * S)), cv2.LINE_AA)
                cv2.line(img, p0, p1, color, max(1, int(2 * S)), cv2.LINE_AA)

    def update_confetti(self, frame, active, power, w, h, S):
        if active and len(self.confetti) < 85:
            for _ in range(3 * power):
                self.confetti.append({
                    "x": random.uniform(0, w),
                    "y": random.uniform(-20, 0),
                    "vx": random.uniform(-2.0, 2.0) * S,
                    "vy": random.uniform(3.2, 6.8) * S,
                    "ang": random.uniform(0, 6.28),
                    "spin": random.uniform(0.15, 0.35),
                    "size": random.uniform(4, 8) * S,
                    "color": random.choice(CONFETTI_COLORS),
                })
        alive = []
        for c in self.confetti:
            c["x"] += c["vx"] + math.sin(c["ang"]) * 1.1 * S
            c["y"] += c["vy"]
            c["ang"] += c["spin"]
            if c["y"] < h + 20:
                rx = max(1, int(abs(math.cos(c["ang"])) * c["size"]))
                ry = max(2, int(c["size"] * 0.7))
                cv2.ellipse(frame, (int(c["x"]), int(c["y"])), (rx, ry),
                            int(math.degrees(c["ang"])), 0, 360, c["color"], -1, cv2.LINE_AA)
                alive.append(c)
        self.confetti = alive

    def update_draw(self, frame, active, power, mask, now):
        h, w = frame.shape[:2]
        S = w / 640.0
        self.intensity += ((1.0 if active else 0.0) - self.intensity) * 0.15
        I = self.intensity
        if I < 0.02:
            self.confetti.clear()
            return frame
        t = now
        beat_hz = 128.0 / 60.0
        beat_phase = (t * beat_hz) % 1.0
        beat_pulse = max(0.0, 1.0 - beat_phase * 2.4)

        # latar belakang digelapkan ala klub
        bg = cv2.convertScaleAbs(frame, alpha=0.35)

        # sorot lampu + bola cahaya
        layer = np.zeros_like(frame)
        n = 7
        for i in range(n):
            color = self.hue_color(t * 95 + i * 25)
            x0 = (i + 0.5) * w / n
            angle = math.sin(t * 2.5 + i * 1.3) * 0.75
            x1 = x0 + math.tan(angle) * h
            pts = np.array([[x0 - 8 * S, 0], [x0 + 8 * S, 0],
                            [x1 + 115 * S, h], [x1 - 115 * S, h]], dtype=np.int32)
            cv2.fillPoly(layer, [pts], color)
        for _ in range(8):
            c = self.hue_color(random.randint(0, 179))
            cv2.circle(layer, (random.randint(0, w - 1), random.randint(0, h - 1)),
                       int(random.randint(25, 75) * S), c, -1)
        layer = cv2.add(layer, self.glow(layer, 5))
        bg = cv2.add(bg, cv2.convertScaleAbs(layer, alpha=0.65))

        # laser (digambar di latar, jadi berada di BELAKANG badan)
        lasers = np.zeros_like(frame)
        self.draw_lasers(lasers, w, h, t, power, S)
        lasers = cv2.add(lasers, self.glow(lasers, 4))
        bg = cv2.add(bg, lasers)

        # bola disko berputar di tengah atas + equalizer spektrum di belakang/bawah
        self.draw_disco_ball(bg, w, t, beat_pulse, S)

        # strobo mengikuti ketukan 128 BPM
        if beat_phase < 0.12:
            bg = cv2.addWeighted(bg, 0.78, np.full_like(bg, 255), 0.22, 0)

        # kilauan
        for _ in range(26):
            cv2.circle(bg, (random.randint(0, w - 1), random.randint(0, h - 1)),
                       random.randint(1, 3), (255, 255, 255), -1)

        # badan di depan, kena cahaya warna-warni
        wash = np.full_like(frame, self.hue_color(t * 65))
        person = cv2.addWeighted(frame, 0.80, wash, 0.20, 0)
        if mask is not None:
            m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            m = cv2.GaussianBlur(m, (0, 0), 3)
            np.copyto(bg, person, where=(m > 0.5)[..., None])

        # confetti pesta & equalizer neon di depan tepi bawah
        self.update_confetti(bg, active, power, w, h, S)
        self.draw_equalizer(bg, w, h, t, beat_pulse, S)

        out = bg
        return cv2.addWeighted(frame, 1 - I, out, I, 0)


# ------------------------------------------- efek: pesta kembang api (5 jari) -
class Fireworks:
    def __init__(self):
        self.sparks = []
        self.next_burst = 0.0
        self.was_active = False

    def burst(self, cx, cy, scale):
        base_hue = random.randint(0, 179)
        for i in range(42):
            ang = (i / 42.0) * 2.0 * math.pi + random.uniform(-0.1, 0.1)
            spd = random.uniform(2.5, 9.5) * scale
            hue = (base_hue + random.randint(-15, 25)) % 180
            bgr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
            col = tuple(int(c) for c in bgr)
            life = random.randint(24, 44)
            self.sparks.append({
                "x": float(cx), "y": float(cy),
                "px": float(cx), "py": float(cy),
                "vx": math.cos(ang) * spd,
                "vy": math.sin(ang) * spd - 1.5 * scale,
                "life": life,
                "max_life": life,
                "color": col,
            })

    def update_draw(self, frame, active, power, origins, scale, now, on_boom=None):
        h, w = frame.shape[:2]
        if active:
            if not self.was_active or now >= self.next_burst:
                pts = origins if origins else [(random.uniform(0.2, 0.8) * w, random.uniform(0.18, 0.45) * h)]
                for (ox, oy) in pts[:2]:
                    bx = max(40.0, min(w - 40.0, ox + random.uniform(-60, 60) * scale))
                    by = max(40.0, min(h * 0.65, oy - random.uniform(70, 130) * scale))
                    self.burst(bx, by, scale)
                if len(self.sparks) > 180:
                    self.sparks = self.sparks[-180:]
                if on_boom is not None:
                    on_boom()
                self.next_burst = now + random.uniform(0.45, 0.85) / power
        self.was_active = active

        alive = []
        for s in self.sparks:
            s["px"], s["py"] = s["x"], s["y"]
            s["x"] += s["vx"]
            s["y"] += s["vy"]
            s["vx"] *= 0.96
            s["vy"] = s["vy"] * 0.96 + 0.18 * scale
            s["life"] -= 1
            if s["life"] > 0:
                fade = s["life"] / s["max_life"]
                col = tuple(int(c * fade) for c in s["color"])
                cv2.line(frame, (int(s["px"]), int(s["py"])),
                         (int(s["x"]), int(s["y"])), col, max(1, int(2.2 * scale)), cv2.LINE_AA)
                if s["life"] > 8 and (s["life"] % 2 == 0 or fade > 0.6):
                    cv2.circle(frame, (int(s["x"]), int(s["y"])),
                               max(1, int(2.5 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
                alive.append(s)
        self.sparks = alive


# ----------------------------------------------------------------- main ----
def load_model_bytes(filename, url):
    """Muat file model MediaPipe (unduh otomatis jika belum tersedia)."""
    for candidate in (os.path.join(SCRIPT_DIR, filename),
                      os.path.join(MODEL_DIR, filename)):
        if os.path.isfile(candidate):
            with open(candidate, "rb") as f:
                return f.read()

    os.makedirs(MODEL_DIR, exist_ok=True)
    target = os.path.join(MODEL_DIR, filename)
    tmp_path = target + ".tmp"
    print(f"Mengunduh model {filename}...")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, \
                open(tmp_path, "wb") as out:
            while chunk := resp.read(65536):
                out.write(chunk)
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    with open(target, "rb") as f:
        return f.read()


def draw_hand_landmarks(frame, landmarks):
    mp_vision.drawing_utils.draw_landmarks(
        frame,
        landmarks,
        HAND_CONNECTIONS,
        HAND_LANDMARK_STYLE,
        HAND_CONNECTION_STYLE,
    )


def main():
    cap, cfg = select_camera()
    if cap is None:
        print("Keluar.")
        return

    hand_options = mp_vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(
            model_asset_buffer=load_model_bytes(HAND_MODEL_NAME, HAND_MODEL_URL)
        ),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    selfie_options = mp_vision.ImageSegmenterOptions(
        base_options=mp_tasks.BaseOptions(
            model_asset_buffer=load_model_bytes(SELFIE_MODEL_NAME, SELFIE_MODEL_URL)
        ),
        running_mode=mp_vision.RunningMode.VIDEO,
        output_confidence_masks=True,
        output_category_mask=False,
    )

    rain, hearts, disco, fireworks = Rain(), Hearts(), Disco(), Fireworks()
    audio = AudioEngine(find_music_file())
    last_seen = {"rain": 0.0, "heart": 0.0, "disco": 0.0, "firework": 0.0}
    power = {"rain": 1, "heart": 1, "disco": 1, "firework": 1}

    display_width = DISPLAY_WIDTH
    need_resize = True
    fullscreen = False
    spawn_tick = 0
    start_mono = time.monotonic()
    last_ts_ms = -1
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    try:
        with mp_vision.HandLandmarker.create_from_options(hand_options) as hands, \
                mp_vision.ImageSegmenter.create_from_options(selfie_options) as selfie:
            while True:
                ok, raw = cap.read()
                if not ok:
                    if cv2.waitKey(10) & 0xFF == ord("q"):
                        break
                    continue

                raw = cv2.flip(raw, 1)  # mode cermin
                fh, fw = raw.shape[:2]

                # gambar kecil untuk deteksi (ringan), gambar besar untuk ditampilkan
                if fw > PROCESS_WIDTH:
                    small = cv2.resize(raw, (PROCESS_WIDTH, int(fh * PROCESS_WIDTH / fw)))
                else:
                    small = raw
                if fw != display_width:
                    frame = cv2.resize(raw, (display_width, int(fh * display_width / fw)))
                else:
                    frame = raw
                h, w = frame.shape[:2]
                S = w / 640.0
                now = time.time()
                ts_ms = max(last_ts_ms + 1, int((time.monotonic() - start_mono) * 1000))
                last_ts_ms = ts_ms

                rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = hands.detect_for_video(mp_image, ts_ms)

                counts = {"rain": 0, "heart": 0, "disco": 0, "firework": 0}
                heart_pts = []  # (x, y, jumlah hati yang muncul)
                big_pts = []    # posisi hati besar
                fw_pts = []     # posisi ledakan kembang api

                if res.hand_landmarks:
                    hand_list = res.hand_landmarks
                    center = two_hand_heart(hand_list)  # cek love 2 tangan lebih dulu

                    for i, lm in enumerate(hand_list):
                        draw_hand_landmarks(frame, lm)

                        side = "Right"
                        if i < len(res.handedness) and res.handedness[i]:
                            side = res.handedness[i][0].category_name or "Right"
                        side_id = "Kiri" if side == "Left" else "Kanan"
                        up = fingers_up(lm)

                        gesture = ""
                        if center:
                            counts["heart"] += 1
                            gesture = "Love 2 tangan"
                        elif is_finger_heart(lm, up):
                            counts["heart"] += 1
                            px = (lm[4].x + lm[8].x) / 2 * w
                            py = (lm[4].y + lm[8].y) / 2 * h
                            heart_pts.append((px, py, 3))
                            big_pts.append((px, py))
                            gesture = "Love"
                        elif is_thumb_down(lm, up):
                            counts["rain"] += 1
                            gesture = "Jempol bawah"
                        elif is_rock(lm, up):
                            counts["disco"] += 1
                            gesture = "Metal"
                        elif is_open_palm(lm, up):
                            counts["firework"] += 1
                            fw_pts.append((lm[9].x * w, lm[9].y * h))
                            gesture = "Kembang Api"

                        x, y = int(lm[0].x * w), int(lm[0].y * h)
                        text = f"{side_id}: {sum(up)} jari"
                        if gesture:
                            text += f" | {gesture}"
                        cv2.putText(frame, text, (int(x - 60 * S), int(y + 40 * S)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * S, (0, 255, 0),
                                    max(1, round(1.5 * S)))
                        names = [FINGER_NAMES[k] for k, v in enumerate(up) if v]
                        cv2.putText(frame, ", ".join(names), (int(x - 60 * S), int(y + 65 * S)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * S, (255, 255, 0), 1)

                    if center:
                        cxp, cyp = center[0] * w, center[1] * h
                        heart_pts.append((cxp, cyp, 6))
                        big_pts.append((cxp, cyp))

                for k, c in counts.items():
                    if c > 0:
                        last_seen[k] = now
                        power[k] = min(2, c)  # 2 tangan = efek lebih heboh

                rain_on = now - last_seen["rain"] < HOLD_TIME
                heart_on = now - last_seen["heart"] < HOLD_TIME
                disco_on = now - last_seen["disco"] < HOLD_TIME
                fw_on = now - last_seen["firework"] < HOLD_TIME

                audio.update(now)
                if heart_on and not hearts.was_active:
                    for (hx, hy, _cnt) in heart_pts:
                        hearts.spawn(hx, hy, 14, S, burst=True)
                hearts.was_active = heart_on

                # segmentasi badan hanya dihitung saat disko aktif (supaya ringan)
                mask = None
                if disco_on or disco.intensity > 0.05:
                    try:
                        seg_res = selfie.segment_for_video(mp_image, ts_ms)
                        if seg_res.confidence_masks:
                            mask = np.squeeze(
                                seg_res.confidence_masks[0].numpy_view()
                            ).copy()
                    except Exception:
                        mask = None

                # terapkan efek
                frame = rain.update_draw(frame, rain_on, power["rain"], now)
                frame = disco.update_draw(frame, disco_on, power["disco"], mask, now)
                fireworks.update_draw(frame, fw_on, power["firework"], fw_pts, S, now)

                # hati muncul lebih jarang dan jumlah total dibatasi
                spawn_tick += 1
                if (spawn_tick % HEART_SPAWN_EVERY == 0
                        and len(hearts.particles) < HEART_MAX_PARTICLES):
                    for (hx, hy, cnt) in heart_pts:
                        hearts.spawn(hx, hy, cnt, S)
                hearts.update_draw(frame, big_pts, S, now, active=heart_on)

                # lencana status lagu di pojok kiri atas
                snd_label = "MUTE" if audio.muted else "LOOP"
                status = f"Lagu: {audio.music_name} [{snd_label}]"
                cv2.rectangle(frame, (8, 8), (min(w - 8, int(330 * S)), int(32 * S)), (0, 0, 0), -1)
                cv2.putText(frame, status, (14, int(24 * S)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.46 * S, (120, 255, 200) if not audio.muted else (120, 120, 255), 1)

                # teks bantuan
                cv2.putText(frame, "Jempol bawah=Hujan | Love=Hati | Metal=Disko | 5 Jari=Kembang Api",
                            (10, int(h - 34 * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.47 * S,
                            (255, 255, 255), max(1, round(1.3 * S)))
                cv2.putText(frame, "m=mute lagu | f=layar penuh | +/-=ukuran | c=kamera | q=keluar",
                            (10, int(h - 12 * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * S,
                            (210, 210, 210), 1)

                if need_resize:
                    cv2.resizeWindow(WIN, w, h)
                    need_resize = False
                cv2.imshow(WIN, frame)

                key = cv2.waitKey(1) & 0xFF
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("q"):
                    break
                elif key == ord("m"):
                    audio.muted = not audio.muted
                elif key == ord("f"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        WIN, cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                    if not fullscreen:
                        need_resize = True
                elif key in (ord("+"), ord("=")):
                    display_width = min(1600, display_width + 160)
                    need_resize = True
                elif key in (ord("-"), ord("_")):
                    display_width = max(640, display_width - 160)
                    need_resize = True
                elif key == ord("c"):  # buka lagi menu pilih kamera
                    cap.release()
                    cap, new_cfg = select_camera(cfg)
                    if cap is None:
                        return
                    cfg = new_cfg
                    need_resize = True
    finally:
        audio.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()