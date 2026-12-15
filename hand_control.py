"""Керування мишею жестами через вебкамеру.
Запуск: python hand_control.py
"""
from __future__ import annotations

import math
import json
import os
from pathlib import Path
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

# OpenCV's bundled Qt does not include a Wayland platform plugin; display its
# preview through XWayland while mouse/keyboard input remains Wayland-native.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import mediapipe as mp

# Налаштування, які можна змінювати під камеру/екран.
CAMERA_ID = int(os.environ.get("HAND_CAMERA", "0"))
FRAME_WIDTH = max(160, int(os.environ.get("HAND_WIDTH", "320")))
FRAME_HEIGHT = max(120, int(os.environ.get("HAND_HEIGHT", "240")))
EDGE_MARGIN = 0.12          # частина кадру, що утворює активну область
SCREEN_MARGIN = 0.04        # залишити курсор усередині країв монітора
SMOOTHING = 0.16            # для плавного наведення між асинхронними результатами трекера
PINCH_PRESS_DISTANCE = 0.030
PINCH_RELEASE_DISTANCE = 0.068
PINCH_HOLD_SECONDS = 0.14
PINCH_RELEASE_SECONDS = 0.10
CLICK_COOLDOWN = 0.35
HOTKEY_COOLDOWN = 1.2
HOTKEY_HOLD_SECONDS = 0.45
HOTKEY_RELEASE_SECONDS = 0.25
SCROLL_SPEED = 0.8
SCROLL_MIN_DELTA = 0.012
TRACKER_MAX_FPS = 24

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_up(landmarks) -> tuple[bool, bool, bool, bool]:
    """Стани вказівного, середнього, безіменного пальців і мізинця."""
    lm = landmarks
    # У дзеркальному прев'ю напрям великого пальця міняється залежно від руки;
    # для жестів нижче великий палець не потрібен.
    return tuple(lm[tip].y < lm[tip - 2].y - 0.02 for tip in (8, 12, 16, 20))


def hand_model_path() -> Path:
    """Завантажує офіційну модель один раз у локальний кеш користувача."""
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    model_path = cache_root / "hand_control" / "hand_landmarker.task"
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = model_path.with_suffix(".task.part")
    try:
        with urlopen(MODEL_URL, timeout=45) as response, partial_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        if partial_path.stat().st_size < 1_000_000:
            raise RuntimeError("Завантажений файл моделі неповний.")
        partial_path.replace(model_path)
    except (OSError, URLError, RuntimeError) as exc:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Не вдалося завантажити модель MediaPipe. Перевірте інтернет і повторіть запуск; "
            "модель зберігається в ~/.cache/hand_control/hand_landmarker.task. "
            f"Деталі: {exc}"
        ) from exc
    return model_path


def draw_hand(frame, landmarks) -> None:
    h, w = frame.shape[:2]
    points = [(int(point.x * w), int(point.y * h)) for point in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (80, 220, 120), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 4, (40, 80, 255), -1, cv2.LINE_AA)


class HyprlandInput:
    """Рух курсора через Hyprland IPC, натискання через ydotool/uinput."""

    def __init__(self) -> None:
        signature = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
        if not signature or not runtime_dir or not os.environ.get("WAYLAND_DISPLAY"):
            raise RuntimeError("Запустіть програму всередині сеансу Hyprland/Wayland.")
        if not shutil.which("ydotool"):
            raise RuntimeError("Не знайдено ydotool. Встановіть його: sudo pacman -S ydotool")

        self.hypr_socket = os.path.join(runtime_dir, "hypr", signature, ".socket.sock")
        try:
            raw = subprocess.run(
                ["hyprctl", "-j", "monitors"], check=True, capture_output=True, text=True, timeout=3
            ).stdout
            monitors = json.loads(raw)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Не вдалося отримати список моніторів Hyprland: {exc}") from exc
        focused = next((m for m in monitors if m.get("focused")), None)
        if not focused:
            raise RuntimeError("Hyprland не повернув активний монітор.")
        self.x = int(focused["x"])
        self.y = int(focused["y"])
        scale = float(focused.get("scale", 1) or 1)
        self.width = round(int(focused["width"]) / scale)
        self.height = round(int(focused["height"]) / scale)
        self._last_cursor = None
        if int(focused.get("transform", 0)) % 2:
            self.width, self.height = self.height, self.width
        self._move_queue = queue.Queue(maxsize=1)
        self._move_error = None
        self._move_thread = threading.Thread(target=self._move_worker, daemon=True)
        self._move_thread.start()

    def _ydotool(self, *args: str) -> None:
        try:
            subprocess.run(["ydotool", *args], check=True, capture_output=True, text=True, timeout=2)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "невідома помилка").strip()
            raise RuntimeError(f"ydotool не зміг надіслати ввід: {detail}") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Не вдалося запустити ydotool: {exc}") from exc

    def move(self, x: int, y: int) -> None:
        if self._move_error:
            raise RuntimeError(f"Помилка переміщення курсора: {self._move_error}")
        try:
            self._move_queue.put_nowait((x, y))
        except queue.Full:
            try:
                self._move_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._move_queue.put_nowait((x, y))
            except queue.Full:
                pass

    def _move_worker(self) -> None:
        while True:
            point = self._move_queue.get()
            if point is None:
                return
            x, y = point
            if self._last_cursor is not None:
                if abs(x - self._last_cursor[0]) < 2 and abs(y - self._last_cursor[1]) < 2:
                    continue
            try:
                self._move_now(x, y)
                self._last_cursor = (x, y)
            except Exception as exc:
                self._move_error = exc

    def _move_now(self, x: int, y: int) -> None:
        if self._last_cursor is not None:
            if abs(x - self._last_cursor[0]) < 2 and abs(y - self._last_cursor[1]) < 2:
                return
        # New Hyprland releases evaluate dispatcher arguments as Lua.
        command = f"/dispatch hl.dsp.cursor.move({{ x = {x}, y = {y} }})".encode()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as ipc:
            ipc.settimeout(0.2)
            ipc.connect(self.hypr_socket)
            ipc.sendall(command)
            ipc.shutdown(socket.SHUT_WR)
            response = ipc.recv(256).decode(errors="replace").strip()
            if response and response.lower() != "ok":
                raise RuntimeError(f"Hyprland не перемістив курсор: {response}")
            self._last_cursor = (x, y)

    def close(self) -> None:
        try:
            self._move_queue.put_nowait(None)
        except queue.Full:
            try:
                self._move_queue.get_nowait()
            except queue.Empty:
                pass
            self._move_queue.put_nowait(None)
        self._move_thread.join(timeout=0.5)

    def left_down(self) -> None:
        self._ydotool("click", "0x40")

    def left_up(self) -> None:
        self._ydotool("click", "0x80")

    def scroll(self, ticks: int) -> None:
        if ticks:
            self._ydotool("mousemove", "--wheel", "--", "0", str(ticks))

    def super_a(self) -> None:
        # KEY_LEFTMETA=125, KEY_A=30 (Linux input-event-codes.h).
        self._ydotool("key", "125:1", "30:1", "30:0", "125:0")


def main() -> int:
    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_V4L2)
    if not cap.isOpened():
        # Some USB and PipeWire cameras only expose themselves through OpenCV's auto backend.
        cap.release()
        cap = cv2.VideoCapture(CAMERA_ID)
    # MJPEG avoids USB bandwidth bottlenecks common with raw YUYV webcam modes.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("Не вдалося відкрити камеру. Перевірте CAMERA_ID та доступ до вебкамери.")
        return 1
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Камера {CAMERA_ID}: {actual_w}×{actual_h}; ціль — 30 FPS")

    try:
        controller = HyprlandInput()
    except RuntimeError as exc:
        cap.release()
        print(f"Помилка вводу: {exc}")
        return 1
    screen_w, screen_h = controller.width, controller.height
    screen_x, screen_y = controller.x, controller.y
    active = False
    dragging = False
    cursor_x = cursor_y = None
    last_click = last_hotkey = 0.0
    hotkey_armed = True
    pinch_started = pinch_release_started = None
    three_started = three_release_started = None
    scroll_started = None
    scroll_ready = False
    open_palm_started = fist_started = None
    status = ""
    scroll_anchor = None
    previous_frame_time = None
    displayed_fps = 0.0
    last_submit_time = 0.0
    status_until = 0.0
    last_result_sequence = 0
    cv2.namedWindow("Керування жестами", cv2.WINDOW_NORMAL)

    try:
        model_path = hand_model_path()
        result_lock = threading.Lock()
        result_state = {"result": None, "received_at": 0.0, "tracker_fps": 0.0, "sequence": 0}
        previous_result_at = None

        def on_hand_result(result, output_image, timestamp_ms):
            nonlocal previous_result_at
            received_at = time.monotonic()
            with result_lock:
                if previous_result_at is not None:
                    interval = max(received_at - previous_result_at, 0.001)
                    result_state["tracker_fps"] = 1.0 / interval
                previous_result_at = received_at
                result_state["result"] = result
                result_state["received_at"] = received_at
                result_state["sequence"] += 1

        def make_landmarker_options(delegate):
            return mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(model_path),
                    delegate=delegate,
                ),
                running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
                num_hands=1,
                min_hand_detection_confidence=0.50,
                min_hand_presence_confidence=0.40,
                min_tracking_confidence=0.45,
                result_callback=on_hand_result,
            )

        try:
            hands = mp.tasks.vision.HandLandmarker.create_from_options(
                make_landmarker_options(mp.tasks.BaseOptions.Delegate.GPU)
            )
            print("MediaPipe: використовується GPU")
        except Exception as gpu_error:
            print(f"MediaPipe GPU недоступний, використовую CPU: {gpu_error}")
            hands = mp.tasks.vision.HandLandmarker.create_from_options(
                make_landmarker_options(mp.tasks.BaseOptions.Delegate.CPU)
            )

        with hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    status = "НЕМАЄ ВІДЕО З КАМЕРИ"
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                now = time.monotonic()
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                # MediaPipe runs asynchronously. Submitting more than this only makes an
                # ever older queue on slower CPUs; keep the newest frames for tracking.
                if now - last_submit_time >= 1.0 / TRACKER_MAX_FPS:
                    hands.detect_async(mp_image, int(now * 1000))
                    last_submit_time = now
                with result_lock:
                    result = result_state["result"]
                    result_received_at = result_state["received_at"]
                    tracker_fps = result_state["tracker_fps"]
                    result_sequence = result_state["sequence"]
                new_result = result_sequence != last_result_sequence
                if new_result:
                    last_result_sequence = result_sequence
                if now - result_received_at > 0.35:
                    result = None
                gesture = "Покажіть руку"

                # Активна область камери відповідає всьому екрану.
                x1, y1 = int(w * EDGE_MARGIN), int(h * EDGE_MARGIN)
                x2, y2 = int(w * (1 - EDGE_MARGIN)), int(h * (1 - EDGE_MARGIN))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 190, 255), 2)

                if result and result.hand_landmarks:
                    lm = result.hand_landmarks[0]
                    draw_hand(frame, lm)
                    index, middle, ring, pinky = fingers_up(lm)
                    pinch = distance(lm[4], lm[8])
                    two_finger_pose = index and middle and not ring and not pinky
                    three_finger_pose = index and middle and ring and not pinky
                    open_palm = index and middle and ring and pinky
                    fist = not (index or middle or ring or pinky)

                    # Долоня вмикає керування, кулак переводить його в паузу.
                    if new_result:
                        if open_palm:
                            fist_started = None
                            if open_palm_started is None:
                                open_palm_started = now
                            elif not active and now - open_palm_started >= 0.65:
                                active = True
                                cursor_x = cursor_y = None
                                status = "Керування увімкнено долонею"
                                status_until = now + 2.0
                        elif fist:
                            open_palm_started = None
                            if fist_started is None:
                                fist_started = now
                            elif active and now - fist_started >= 0.65:
                                active = False
                                if dragging:
                                    controller.left_up()
                                    dragging = False
                                status = "Пауза: кулак"
                                status_until = now + 2.0
                        else:
                            open_palm_started = fist_started = None

                    if active:
                        # Під час щипка курсор слідує за його центром, тож жест
                        # працює і коли класифікатор опускає вказівний палець.
                        pointer_mode = (index or pinch < PINCH_RELEASE_DISTANCE or dragging)
                        if open_palm or fist or (not dragging and (two_finger_pose or three_finger_pose)):
                            pointer_mode = False
                        if pointer_mode:
                            if pinch < PINCH_RELEASE_DISTANCE or dragging:
                                px = (lm[4].x + lm[8].x) / 2
                                py = (lm[4].y + lm[8].y) / 2
                            else:
                                px, py = lm[8].x, lm[8].y
                            px = min(max(px, EDGE_MARGIN), 1 - EDGE_MARGIN)
                            py = min(max(py, EDGE_MARGIN), 1 - EDGE_MARGIN)
                            usable_w = max(1, screen_w - 2 * SCREEN_MARGIN * screen_w)
                            usable_h = max(1, screen_h - 2 * SCREEN_MARGIN * screen_h)
                            target_x = screen_x + SCREEN_MARGIN * screen_w + (px - EDGE_MARGIN) / (1 - 2 * EDGE_MARGIN) * usable_w
                            target_y = screen_y + SCREEN_MARGIN * screen_h + (py - EDGE_MARGIN) / (1 - 2 * EDGE_MARGIN) * usable_h
                            target_x = min(max(target_x, screen_x + 1), screen_x + screen_w - 2)
                            target_y = min(max(target_y, screen_y + 1), screen_y + screen_h - 2)
                            cursor_x = target_x if cursor_x is None else cursor_x + (target_x - cursor_x) * SMOOTHING
                            cursor_y = target_y if cursor_y is None else cursor_y + (target_y - cursor_y) * SMOOTHING
                            controller.move(int(cursor_x), int(cursor_y))
                            gesture = "Перетягування" if dragging else "Рух курсора"

                        # Гістерезис і коротке підтвердження прибирають випадкові кліки.
                        if new_result:
                            if pinch < PINCH_PRESS_DISTANCE:
                                pinch_release_started = None
                                if pinch_started is None:
                                    pinch_started = now
                                elif (not dragging and now - pinch_started >= PINCH_HOLD_SECONDS
                                      and now - last_click >= CLICK_COOLDOWN):
                                    controller.left_down()
                                    dragging = True
                                    last_click = now
                                    gesture = "Перетягування"
                            else:
                                pinch_started = None
                                if dragging and pinch > PINCH_RELEASE_DISTANCE:
                                    if pinch_release_started is None:
                                        pinch_release_started = now
                                    elif now - pinch_release_started >= PINCH_RELEASE_SECONDS:
                                        controller.left_up()
                                        dragging = False
                                        pinch_release_started = None
                                        gesture = "Клік завершено"
                                else:
                                    pinch_release_started = None

                        # Два підняті пальці мають устоятися перед початком прокрутки.
                        if new_result:
                            if two_finger_pose and pinch >= PINCH_RELEASE_DISTANCE:
                                if scroll_started is None:
                                    scroll_started = now
                                scroll_ready = now - scroll_started >= 0.18
                            else:
                                scroll_started = None
                                scroll_ready = False
                                scroll_anchor = None
                        if new_result and scroll_ready and two_finger_pose:
                            y = (lm[8].y + lm[12].y) / 2
                            if scroll_anchor is not None:
                                delta = scroll_anchor - y
                                if abs(delta) >= SCROLL_MIN_DELTA:
                                    ticks = round(delta * 60 * SCROLL_SPEED)
                                    if ticks == 0:
                                        ticks = 1 if delta > 0 else -1
                                    controller.scroll(int(max(-3, min(3, ticks))))
                                    scroll_anchor = y
                            else:
                                scroll_anchor = y
                            gesture = "Прокрутка"

                        # Хоткей надсилається лише після стабільного жесту трьома пальцями.
                        if new_result:
                            if three_finger_pose:
                                three_release_started = None
                                if three_started is None:
                                    three_started = now
                            else:
                                three_started = None
                                if three_release_started is None:
                                    three_release_started = now
                                elif now - three_release_started >= HOTKEY_RELEASE_SECONDS:
                                    hotkey_armed = True
                        if (new_result and three_finger_pose and three_started is not None and hotkey_armed
                                and now - three_started >= HOTKEY_HOLD_SECONDS
                                and now - last_hotkey > HOTKEY_COOLDOWN):
                            try:
                                controller.super_a()
                                status = "Надіслано Super+A"
                                status_until = now + 2.5
                            except Exception as exc:
                                status = f"Хоткей недоступний: {exc}"
                                status_until = now + 5.0
                            hotkey_armed = False
                            last_hotkey = now
                            gesture = "Super+A"
                    else:
                        gesture = "ПАУЗА"

                elif dragging:
                    # Не залишати кнопку затиснутою, коли камера на мить втрачає руку.
                    controller.left_up()
                    dragging = False
                    scroll_anchor = None
                    scroll_ready = False
                    scroll_started = None
                    open_palm_started = fist_started = None
                    pinch_started = pinch_release_started = None
                    three_started = None
                    if three_release_started is None:
                        three_release_started = now
                else:
                    result = None
                    open_palm_started = fist_started = None
                    pinch_started = pinch_release_started = None
                    scroll_ready = False
                    scroll_started = scroll_anchor = None
                    three_started = None
                    if three_release_started is None:
                        three_release_started = now
                    elif now - three_release_started >= HOTKEY_RELEASE_SECONDS:
                        hotkey_armed = True

                # Compact HUD also fits the low-latency 320x240 camera mode.
                hud_w = min(w - 8, 600)
                hud_h = min(h - 8, 128)
                overlay = frame.copy()
                cv2.rectangle(overlay, (4, 4), (hud_w, hud_h), (22, 28, 38), -1)
                frame = cv2.addWeighted(overlay, 0.86, frame, 0.14, 0)
                color = (80, 230, 120) if active else (40, 170, 255)
                state_label = "АКТИВНО" if active else "НЕАКТИВНО — розкрийте долоню"
                cv2.putText(frame, f"{state_label} | {gesture}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1)
                cv2.putText(frame, "1: cursor  |  pinch: click/drag  |  2: scroll", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, .34, (240, 240, 240), 1)
                cv2.putText(frame, "3 fingers: Super+A  |  fist: pause  |  Q: quit", (10, 66), cv2.FONT_HERSHEY_SIMPLEX, .34, (240, 240, 240), 1)
                frame_time = time.monotonic()
                if previous_frame_time is not None:
                    instant_fps = 1.0 / max(frame_time - previous_frame_time, 0.001)
                    displayed_fps = instant_fps if displayed_fps == 0 else displayed_fps * 0.8 + instant_fps * 0.2
                previous_frame_time = frame_time
                cv2.putText(frame, f"UI {displayed_fps:.0f} | MP {tracker_fps:.0f} FPS", (10, 88), cv2.FONT_HERSHEY_SIMPLEX, .38, (240, 240, 240), 1)
                if status and now < status_until:
                    cv2.putText(frame, status[:55], (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, .38, (190, 220, 255), 1)
                cv2.imshow("Керування жестами", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    active = not active
                    status = "Керування увімкнено" if active else "Керування призупинено"
                    status_until = now + 2.0
                    pinch_started = pinch_release_started = None
                    three_started = three_release_started = None
                    scroll_started = scroll_anchor = None
                    scroll_ready = False
                    open_palm_started = fist_started = None
                    if not active and dragging:
                        controller.left_up()
                        dragging = False
    except (RuntimeError, OSError) as exc:
        print(f"Помилка керування: {exc}")
    except KeyboardInterrupt:
        pass
    finally:
        if dragging:
            try:
                controller.left_up()
            except Exception:
                pass
        controller.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
