use std::{
    env, fs,
    io::{Read, Write},
    os::unix::net::UnixStream,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use burn::prelude::*;
use image::RgbImage;
use opencv::{
    core::{self, Mat, Point, Rect, Scalar},
    highgui, imgproc,
    prelude::*,
    videoio,
};
use vtube_trackers::{Detection, HandDetector, HandLandmarker};

const CAMERA_W: i32 = 320;
const CAMERA_H: i32 = 240;
const DETECTION_INTERVAL: Duration = Duration::from_millis(450);
const HAND_LOST_RELEASE: Duration = Duration::from_millis(180);
const HAND_LOST_PAUSE: Duration = Duration::from_millis(800);
const ACTIVATE_HOLD: Duration = Duration::from_millis(600);
const PAUSE_HOLD: Duration = Duration::from_millis(550);
const PINCH_PRESS: f32 = 0.050;
const PINCH_RELEASE: f32 = 0.075;
const PINCH_HOLD: Duration = Duration::from_millis(150);
const PINCH_RELEASE_HOLD: Duration = Duration::from_millis(80);
const SCROLL_TICK_PIXELS: f32 = 0.030;
const CURSOR_ALPHA: f32 = 0.32;
const FRAME_EDGE: f32 = 0.08;
const SCREEN_EDGE: f32 = 0.035;
const MODEL_URLS: [&str; 2] = [
    "https://codeberg.org/MyriadMinds/vtube-trackers/raw/branch/main/weights/hand_detector.bpk",
    "https://codeberg.org/MyriadMinds/vtube-trackers/raw/branch/main/weights/hand_landmarks_detector.bpk",
];
const MODEL_NAMES: [&str; 2] = ["hand_detector.bpk", "hand_landmarks_detector.bpk"];
const MODEL_MIN_BYTES: [u64; 2] = [4_000_000, 10_000_000];
const CONNECTIONS: [(usize, usize); 21] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
];

fn model_paths() -> Result<(PathBuf, PathBuf), String> {
    let cache = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env::var_os("HOME").unwrap_or_default()).join(".cache"));
    let dir = cache.join("hand-control-rs");
    fs::create_dir_all(&dir).map_err(|e| format!("Не можу створити {}: {e}", dir.display()))?;
    let mut paths = Vec::with_capacity(2);
    for i in 0..2 {
        let path = dir.join(MODEL_NAMES[i]);
        let valid = fs::metadata(&path).is_ok_and(|m| m.len() >= MODEL_MIN_BYTES[i]);
        if !valid {
            let part = path.with_extension("bpk.part");
            eprintln!("Завантажую модель {}…", MODEL_NAMES[i]);
            let result = Command::new("curl")
                .args([
                    "--fail",
                    "--location",
                    "--retry",
                    "3",
                    "--silent",
                    "--show-error",
                    "--output",
                ])
                .arg(&part)
                .arg(MODEL_URLS[i])
                .status()
                .map_err(|e| format!("Потрібен curl для завантаження моделі: {e}"))?;
            if !result.success() {
                let _ = fs::remove_file(&part);
                return Err(format!("Не вдалося завантажити {}", MODEL_NAMES[i]));
            }
            let size = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            if size < MODEL_MIN_BYTES[i] {
                let _ = fs::remove_file(&part);
                return Err(format!(
                    "Файл моделі {} неповний ({size} байтів)",
                    MODEL_NAMES[i]
                ));
            }
            fs::rename(&part, &path).map_err(|e| format!("Не можу зберегти модель: {e}"))?;
        }
        paths.push(path);
    }
    Ok((paths.remove(0), paths.remove(0)))
}

struct CursorState {
    latest: Option<(i32, i32)>,
    stop: bool,
    error: Option<String>,
}

/// Coalesces cursor updates so slow IPC never blocks camera processing or piles up stale moves.
struct CursorPump {
    shared: Arc<(Mutex<CursorState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl CursorPump {
    fn new(socket: PathBuf, bounds: (i32, i32, i32, i32)) -> Self {
        let shared = Arc::new((
            Mutex::new(CursorState {
                latest: None,
                stop: false,
                error: None,
            }),
            Condvar::new(),
        ));
        let worker_state = Arc::clone(&shared);
        let worker = thread::spawn(move || {
            loop {
                let (lock, wake) = &*worker_state;
                let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
                while state.latest.is_none() && !state.stop {
                    state = wake.wait(state).unwrap_or_else(|p| p.into_inner());
                }
                if state.stop {
                    break;
                }
                let (x, y) = state.latest.take().unwrap();
                drop(state);
                if let Err(err) = move_cursor_ipc(&socket, bounds, x, y) {
                    let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
                    state.error = Some(err);
                }
            }
        });
        Self {
            shared,
            worker: Some(worker),
        }
    }

    fn send(&self, x: i32, y: i32) {
        let (lock, wake) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
        state.latest = Some((x, y));
        wake.notify_one();
    }

    fn take_error(&self) -> Option<String> {
        self.shared
            .0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .error
            .take()
    }
}

impl Drop for CursorPump {
    fn drop(&mut self) {
        {
            let (lock, wake) = &*self.shared;
            let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
            state.stop = true;
            wake.notify_one();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn move_cursor_ipc(
    socket: &PathBuf,
    bounds: (i32, i32, i32, i32),
    x: i32,
    y: i32,
) -> Result<(), String> {
    let (left, top, width, height) = bounds;
    let x = x.clamp(left, left + width - 1);
    let y = y.clamp(top, top + height - 1);
    let mut stream = UnixStream::connect(socket).map_err(|e| format!("Hyprland IPC: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_millis(150)))
        .ok();
    write!(
        stream,
        "/dispatch hl.dsp.cursor.move({{ x = {x}, y = {y} }})"
    )
    .map_err(|e| format!("Hyprland IPC write: {e}"))?;
    stream.shutdown(std::net::Shutdown::Write).ok();
    let mut reply = [0u8; 256];
    match stream.read(&mut reply) {
        Ok(n) if n > 0 => {
            let response = String::from_utf8_lossy(&reply[..n]).trim().to_string();
            if !response.is_empty() && response.to_lowercase() != "ok" {
                return Err(format!("Hyprland: {response}"));
            }
        }
        Err(e)
            if e.kind() == std::io::ErrorKind::TimedOut
                || e.kind() == std::io::ErrorKind::WouldBlock => {}
        _ => {}
    }
    Ok(())
}

struct HyprInput {
    cursor: CursorPump,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl HyprInput {
    fn new() -> Result<Self, String> {
        let signature = env::var("HYPRLAND_INSTANCE_SIGNATURE")
            .map_err(|_| "Запусти програму в сеансі Hyprland/Wayland".to_string())?;
        if env::var_os("WAYLAND_DISPLAY").is_none() {
            return Err("Не знайдено WAYLAND_DISPLAY".into());
        }
        if Command::new("ydotool")
            .arg("--help")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .is_err()
        {
            return Err("Не знайдено ydotool. Встанови його: sudo pacman -S ydotool".into());
        }
        let runtime =
            env::var("XDG_RUNTIME_DIR").map_err(|_| "Не знайдено XDG_RUNTIME_DIR".to_string())?;
        let output = Command::new("hyprctl")
            .args(["-j", "monitors"])
            .output()
            .map_err(|e| format!("Не можу запустити hyprctl: {e}"))?;
        if !output.status.success() {
            return Err("hyprctl не зміг прочитати список моніторів".into());
        }
        let monitors: serde_json::Value = serde_json::from_slice(&output.stdout)
            .map_err(|e| format!("Невірна відповідь hyprctl: {e}"))?;
        let mon = monitors
            .as_array()
            .and_then(|items| items.iter().find(|m| m["focused"] == true))
            .ok_or("Не знайшов активний монітор")?;
        let scale = mon["scale"].as_f64().filter(|s| *s > 0.0).unwrap_or(1.0);
        let mut w = (mon["width"]
            .as_i64()
            .ok_or("У Hyprland немає ширини монітора")? as f64
            / scale)
            .round() as i32;
        let mut h = (mon["height"]
            .as_i64()
            .ok_or("У Hyprland немає висоти монітора")? as f64
            / scale)
            .round() as i32;
        if mon["transform"].as_i64().unwrap_or(0) % 2 != 0 {
            std::mem::swap(&mut w, &mut h);
        }
        if w < 2 || h < 2 {
            return Err("Hyprland повернув некоректний розмір монітора".into());
        }
        let x = mon["x"].as_i64().unwrap_or(0) as i32;
        let y = mon["y"].as_i64().unwrap_or(0) as i32;
        let socket = PathBuf::from(runtime)
            .join("hypr")
            .join(signature)
            .join(".socket.sock");
        let cursor = CursorPump::new(socket, (x, y, w, h));
        Ok(Self { cursor, x, y, w, h })
    }

    fn move_to(&self, x: i32, y: i32) {
        self.cursor.send(x, y);
    }

    fn ydotool(args: &[&str]) -> Result<(), String> {
        let output = Command::new("ydotool")
            .args(args)
            .output()
            .map_err(|e| format!("Не запустився ydotool: {e}"))?;
        if output.status.success() {
            Ok(())
        } else {
            let reason = String::from_utf8_lossy(&output.stderr).trim().to_string();
            Err(if reason.is_empty() {
                "ydotool не надіслав дію. Перевір ydotoold і /dev/uinput".into()
            } else {
                reason
            })
        }
    }

    fn left_down(&self) -> Result<(), String> {
        Self::ydotool(&["click", "0x40"])
    }
    fn left_up(&self) -> Result<(), String> {
        Self::ydotool(&["click", "0x80"])
    }
    fn scroll(&self, ticks: i32) -> Result<(), String> {
        if ticks == 0 {
            return Ok(());
        }
        let value = ticks.to_string();
        Self::ydotool(&["mousemove", "--wheel", "--", "0", &value])
    }
    fn super_a(&self) -> Result<(), String> {
        Self::ydotool(&["key", "125:1", "30:1", "30:0", "125:0"])
    }
}

fn fingers_up(lm: &[[f32; 3]], frame_h: f32) -> [bool; 4] {
    [8, 12, 16, 20].map(|tip| lm[tip][1] < lm[tip - 2][1] - frame_h * 0.035)
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn as_rgb(mat: &Mat) -> opencv::Result<RgbImage> {
    let mut rgb = Mat::default();
    imgproc::cvt_color(
        mat,
        &mut rgb,
        imgproc::COLOR_BGR2RGB,
        0,
        core::AlgorithmHint::ALGO_HINT_DEFAULT,
    )?;
    let bytes = rgb.data_bytes()?;
    Ok(
        RgbImage::from_raw(rgb.cols() as u32, rgb.rows() as u32, bytes.to_vec())
            .expect("RGB frame"),
    )
}

fn draw_hand(frame: &mut Mat, landmarks: &[[f32; 3]]) {
    for (a, b) in CONNECTIONS {
        let p = landmarks[a];
        let q = landmarks[b];
        let _ = imgproc::line(
            frame,
            Point::new(p[0] as i32, p[1] as i32),
            Point::new(q[0] as i32, q[1] as i32),
            Scalar::new(65.0, 230.0, 110.0, 0.0),
            2,
            imgproc::LINE_AA,
            0,
        );
    }
    for p in landmarks {
        let _ = imgproc::circle(
            frame,
            Point::new(p[0] as i32, p[1] as i32),
            3,
            Scalar::new(40.0, 110.0, 255.0, 0.0),
            -1,
            imgproc::LINE_AA,
            0,
        );
    }
}

fn draw_hud(
    frame: &mut Mat,
    state: &str,
    gesture: &str,
    tracker_debug: &str,
    fps: f32,
    error: Option<&str>,
    edge_x: i32,
    edge_y: i32,
) {
    let width = frame.cols();
    let height = frame.rows();
    let _ = imgproc::rectangle(
        frame,
        Rect::new(
            edge_x,
            edge_y,
            (width - 2 * edge_x).max(1),
            (height - 2 * edge_y).max(1),
        ),
        Scalar::new(240.0, 170.0, 65.0, 0.0),
        1,
        imgproc::LINE_AA,
        0,
    );
    let tint = if state == "АКТИВНО" {
        Scalar::new(50.0, 220.0, 80.0, 0.0)
    } else {
        Scalar::new(40.0, 170.0, 255.0, 0.0)
    };
    let _ = imgproc::put_text(
        frame,
        &format!("{state} | {gesture}"),
        Point::new(12, 24),
        imgproc::FONT_HERSHEY_SIMPLEX,
        0.55,
        tint,
        2,
        imgproc::LINE_AA,
        false,
    );
    let _ = imgproc::put_text(
        frame,
        &format!("{fps:.0} FPS | {tracker_debug}"),
        Point::new(12, 46),
        imgproc::FONT_HERSHEY_SIMPLEX,
        0.42,
        Scalar::new(245.0, 245.0, 245.0, 0.0),
        1,
        imgproc::LINE_AA,
        false,
    );
    if let Some(message) = error {
        let _ = imgproc::put_text(
            frame,
            message,
            Point::new(12, height - 14),
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.42,
            Scalar::new(50.0, 70.0, 255.0, 0.0),
            1,
            imgproc::LINE_AA,
            false,
        );
    }
}

fn env_i32(name: &str, fallback: i32) -> i32 {
    env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|v| *v >= 0)
        .unwrap_or(fallback)
}

fn select_device() -> Device {
    if env::var("HAND_BACKEND").is_ok_and(|value| value.eq_ignore_ascii_case("cpu")) {
        eprintln!("Burn backend: Flex CPU (HAND_BACKEND=cpu)");
        return Device::flex();
    }

    let gpu = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let device = Device::wgpu(DeviceKind::DefaultDevice);
        // Force WGPU initialization here so a missing Vulkan/GPU driver falls back cleanly.
        let _ = Tensor::<1>::zeros([1], &device).into_data();
        device
    }));
    match gpu {
        Ok(device) => {
            eprintln!("Burn backend: WGPU GPU");
            device
        }
        Err(_) => {
            eprintln!("WGPU недоступний — переходжу на Flex CPU. Для GPU перевір Vulkan-драйвер.");
            Device::flex()
        }
    }
}

fn main() -> Result<(), String> {
    // OpenCV's Qt preview often lacks the Wayland plugin on Arch; use XWayland.
    // Set this before any other threads are started (required to mutate env in Rust 2024).
    unsafe {
        env::set_var("QT_QPA_PLATFORM", "xcb");
    }
    let input = HyprInput::new()?;
    let camera_id = env_i32("HAND_CAMERA", 0);
    let width = env_i32("HAND_WIDTH", CAMERA_W).max(160);
    let height = env_i32("HAND_HEIGHT", CAMERA_H).max(120);

    eprintln!("Готую моделі…");
    let (det_path, lm_path) = model_paths()?;
    let device = select_device();
    let detector = HandDetector::new(det_path, &device);
    let landmarker = HandLandmarker::new(lm_path, &device);

    let mut cam = videoio::VideoCapture::new(camera_id, videoio::CAP_ANY)
        .map_err(|e| format!("Не можу відкрити камеру: {e}"))?;
    cam.set(
        videoio::CAP_PROP_FOURCC,
        videoio::VideoWriter::fourcc('M', 'J', 'P', 'G').unwrap_or(0) as f64,
    )
    .ok();
    cam.set(videoio::CAP_PROP_FRAME_WIDTH, width as f64).ok();
    cam.set(videoio::CAP_PROP_FRAME_HEIGHT, height as f64).ok();
    cam.set(videoio::CAP_PROP_FPS, 30.0).ok();
    cam.set(videoio::CAP_PROP_BUFFERSIZE, 1.0).ok();
    if !cam.is_opened().map_err(|e| e.to_string())? {
        return Err(format!(
            "Камера {camera_id} не відкрилася. Спробуй HAND_CAMERA=1 cargo run --release"
        ));
    }

    highgui::named_window("Hand Control Rust", highgui::WINDOW_NORMAL).map_err(|e| format!("Не можу створити вікно прев’ю: {e}. На Wayland встанови xorg-xwayland і запускай з QT_QPA_PLATFORM=xcb"))?;

    let mut detection: Option<Detection> = None;
    let mut last_palm_detection = Instant::now() - DETECTION_INTERVAL;
    let mut active = false;
    let mut dragging = false;
    let mut open_since: Option<Instant> = None;
    let mut fist_since: Option<Instant> = None;
    let mut last_hand_at: Option<Instant> = None;
    let mut pinch_since: Option<Instant> = None;
    let mut pinch_release_since: Option<Instant> = None;
    let mut scroll_since: Option<Instant> = None;
    let mut scroll_y: Option<f32> = None;
    let mut scroll_remainder = 0.0f32;
    let mut three_since: Option<Instant> = None;
    let mut hotkey_armed = true;
    let mut last_hotkey = Instant::now() - Duration::from_secs(2);
    let mut smoothed: Option<(f32, f32)> = None;
    let mut last_click = Instant::now() - Duration::from_secs(1);
    let mut fps_timer = Instant::now();
    let mut fps_frames = 0u32;
    let mut fps = 0.0f32;
    let mut status = String::new();
    let mut status_until = Instant::now();

    loop {
        let mut raw = Mat::default();
        if !cam.read(&mut raw).map_err(|e| e.to_string())? || raw.empty() {
            continue;
        }
        let mut frame = Mat::default();
        core::flip(&raw, &mut frame, 1).map_err(|e| e.to_string())?;
        let frame_w = frame.cols().max(1) as f32;
        let frame_h = frame.rows().max(1) as f32;
        let edge_x = (frame_w * FRAME_EDGE) as i32;
        let edge_y = (frame_h * FRAME_EDGE) as i32;
        let rgb = as_rgb(&frame).map_err(|e| format!("Не можу підготувати кадр: {e}"))?;
        let now = Instant::now();
        fps_frames += 1;
        if fps_timer.elapsed() >= Duration::from_secs(1) {
            fps = fps_frames as f32 / fps_timer.elapsed().as_secs_f32();
            fps_frames = 0;
            fps_timer = Instant::now();
        }

        if now.duration_since(last_palm_detection) >= DETECTION_INTERVAL {
            last_palm_detection = now;
            detection = detector
                .run_detection(&rgb, Some(0.45), Some(0.3))
                .map_err(|e| format!("Помилка детектора долоні: {e}"))?
                .into_iter()
                .max_by(|a, b| a.confidence.total_cmp(&b.confidence));
        }

        let hand = if let Some(region) = detection.as_ref() {
            let result = landmarker
                .run_detection(&rgb, std::slice::from_ref(region))
                .map_err(|e| format!("Помилка відстеження руки: {e}"))?
                .into_iter()
                .next();
            // The tuple's second value is handedness (left/right), NOT confidence.
            // Filtering it as confidence caused the left hand to disappear.
            result.map(|(landmarks, _handedness)| landmarks)
        } else {
            None
        };
        let mut gesture = "пошук долоні";
        let mut tracker_debug = detection
            .as_ref()
            .map(|region| format!("detector {:.2}", region.confidence))
            .unwrap_or_else(|| "долоню не знайдено".into());

        if let Some(hand) = hand {
            tracker_debug = "landmarks OK".into();
            last_hand_at = Some(now);
            detection = Some(hand.clone());
            let lm = &hand.screen_landmarks;
            let fingers = fingers_up(lm, frame_h);
            let finger_count = fingers.iter().filter(|&&is_up| is_up).count();
            let is_fist = finger_count == 0;
            let is_open_palm = finger_count == 4;
            let two_fingers = fingers[0] && fingers[1] && !fingers[2] && !fingers[3];
            let three_fingers = fingers[0] && fingers[1] && fingers[2] && !fingers[3];

            if !active && is_open_palm {
                let started = open_since.get_or_insert(now);
                if now.duration_since(*started) >= ACTIVATE_HOLD {
                    active = true;
                    open_since = None;
                    smoothed = None;
                    status = "Керування увімкнено".into();
                    status_until = now + Duration::from_secs(2);
                }
            } else {
                open_since = None;
            }

            if active && is_fist {
                let started = fist_since.get_or_insert(now);
                if now.duration_since(*started) >= PAUSE_HOLD {
                    active = false;
                    fist_since = None;
                    if dragging {
                        let _ = input.left_up();
                        dragging = false;
                    }
                    pinch_since = None;
                    pinch_release_since = None;
                    scroll_y = None;
                    scroll_since = None;
                    status = "Пауза: кулак".into();
                    status_until = now + Duration::from_secs(2);
                }
            } else {
                fist_since = None;
            }

            let pinch_ratio = distance(lm[4], lm[8]) / frame_h;
            let pinched = if dragging {
                pinch_ratio < PINCH_RELEASE
            } else {
                pinch_ratio < PINCH_PRESS
            };
            if is_fist || is_open_palm {
                pinch_since = None;
                pinch_release_since = None;
                if dragging {
                    let _ = input.left_up();
                    dragging = false;
                }
            }
            if active {
                // Move with the index, and with the pinch midpoint while clicking or dragging.
                let pointer_mode = dragging
                    || pinched
                    || (fingers[0] && !fingers[1] && !fingers[2] && !fingers[3]);
                let blocked_pose = is_open_palm
                    || is_fist
                    || (two_fingers && !dragging)
                    || (three_fingers && !dragging);
                if pointer_mode && !blocked_pose {
                    let (px, py) = if pinched || dragging {
                        ((lm[4][0] + lm[8][0]) * 0.5, (lm[4][1] + lm[8][1]) * 0.5)
                    } else {
                        (lm[8][0], lm[8][1])
                    };
                    let usable_x = (1.0 - 2.0 * FRAME_EDGE).max(0.01);
                    let usable_y = usable_x;
                    let nx = ((px / frame_w - FRAME_EDGE) / usable_x).clamp(0.0, 1.0);
                    let ny = ((py / frame_h - FRAME_EDGE) / usable_y).clamp(0.0, 1.0);
                    let sx = input.x as f32
                        + (SCREEN_EDGE + nx * (1.0 - 2.0 * SCREEN_EDGE)) * input.w as f32;
                    let sy = input.y as f32
                        + (SCREEN_EDGE + ny * (1.0 - 2.0 * SCREEN_EDGE)) * input.h as f32;
                    let target = (sx as i32, sy as i32);
                    let smooth = smoothed
                        .map(|p| {
                            (
                                p.0 + (target.0 as f32 - p.0) * CURSOR_ALPHA,
                                p.1 + (target.1 as f32 - p.1) * CURSOR_ALPHA,
                            )
                        })
                        .unwrap_or((target.0 as f32, target.1 as f32));
                    smoothed = Some(smooth);
                    input.move_to(smooth.0 as i32, smooth.1 as i32);
                    gesture = if dragging {
                        "перетягування"
                    } else if pinched {
                        "щипок"
                    } else {
                        "рух курсора"
                    };
                }

                // Pinch has separate press/release thresholds and time confirmation.
                if !is_fist && !is_open_palm && pinch_ratio < PINCH_PRESS {
                    pinch_release_since = None;
                    let started = pinch_since.get_or_insert(now);
                    if !dragging
                        && now.duration_since(*started) >= PINCH_HOLD
                        && now.duration_since(last_click) >= Duration::from_millis(350)
                    {
                        match input.left_down() {
                            Ok(()) => {
                                dragging = true;
                                last_click = now;
                                gesture = "клік / перетягування";
                            }
                            Err(e) => {
                                status = e;
                                status_until = now + Duration::from_secs(5);
                            }
                        }
                    }
                } else if !is_fist && !is_open_palm && pinch_ratio > PINCH_RELEASE {
                    pinch_since = None;
                    if dragging {
                        let started = pinch_release_since.get_or_insert(now);
                        if now.duration_since(*started) >= PINCH_RELEASE_HOLD {
                            if let Err(e) = input.left_up() {
                                status = e;
                                status_until = now + Duration::from_secs(5);
                            }
                            dragging = false;
                            pinch_release_since = None;
                            last_click = now;
                        }
                    }
                } else {
                    if !dragging && pinch_ratio >= PINCH_PRESS {
                        // A pinch must stay below the press threshold for the full hold time.
                        pinch_since = None;
                    }
                    if dragging && pinch_ratio <= PINCH_RELEASE {
                        // Release must stay beyond the wider threshold continuously.
                        pinch_release_since = None;
                    }
                }

                // Scroll only after a stable two-finger pose; retain fractional movement.
                if two_fingers && !dragging {
                    let started = scroll_since.get_or_insert(now);
                    if now.duration_since(*started) >= Duration::from_millis(220) {
                        let y = (lm[8][1] + lm[12][1]) * 0.5;
                        if let Some(previous) = scroll_y {
                            scroll_remainder += previous - y;
                            let tick_size = frame_h * SCROLL_TICK_PIXELS;
                            let ticks = (scroll_remainder / tick_size).trunc() as i32;
                            if ticks != 0 {
                                let bounded = ticks.clamp(-3, 3);
                                scroll_remainder -= bounded as f32 * tick_size;
                                if let Err(e) = input.scroll(bounded) {
                                    status = e;
                                    status_until = now + Duration::from_secs(5);
                                }
                            }
                        }
                        scroll_y = Some(y);
                        gesture = "прокрутка";
                    }
                } else {
                    scroll_since = None;
                    scroll_y = None;
                    scroll_remainder = 0.0;
                }

                // One Super+A per held gesture; it rearms after releasing the pose.
                if three_fingers && !dragging {
                    let started = three_since.get_or_insert(now);
                    if hotkey_armed
                        && now.duration_since(*started) >= Duration::from_millis(550)
                        && now.duration_since(last_hotkey) >= Duration::from_millis(1200)
                    {
                        match input.super_a() {
                            Ok(()) => {
                                status = "Надіслано Super+A".into();
                                status_until = now + Duration::from_secs(3);
                            }
                            Err(e) => {
                                status = e;
                                status_until = now + Duration::from_secs(5);
                            }
                        }
                        last_hotkey = now;
                        hotkey_armed = false;
                        gesture = "Super+A";
                    }
                } else {
                    three_since = None;
                    hotkey_armed = true;
                }
            } else {
                pinch_since = None;
                pinch_release_since = None;
                if dragging {
                    let _ = input.left_up();
                    dragging = false;
                }
                gesture = if open_since.is_some() {
                    "відкриту долоню для старту…"
                } else {
                    "неактивно"
                };
            }
            draw_hand(&mut frame, lm);
        } else {
            if let Some(region) = detection.as_ref() {
                let x1 = (region.x_center - region.width * 0.5).round() as i32;
                let y1 = (region.y_center - region.height * 0.5).round() as i32;
                let rw = region.width.round().max(1.0) as i32;
                let rh = region.height.round().max(1.0) as i32;
                let _ = imgproc::rectangle(
                    &mut frame,
                    Rect::new(x1, y1, rw, rh),
                    Scalar::new(30.0, 180.0, 255.0, 0.0),
                    2,
                    imgproc::LINE_AA,
                    0,
                );
                tracker_debug = format!("долоню знайдено {:.2}, шукаю точки", region.confidence);
            }
            if last_hand_at.is_none_or(|last| now.duration_since(last) >= HAND_LOST_RELEASE) {
                if dragging {
                    let _ = input.left_up();
                    dragging = false;
                }
                pinch_since = None;
                pinch_release_since = None;
                scroll_since = None;
                scroll_y = None;
                three_since = None;
                open_since = None;
                fist_since = None;
            }
            if last_hand_at.is_some_and(|last| now.duration_since(last) >= HAND_LOST_PAUSE) {
                active = false;
                smoothed = None;
                open_since = None;
            }
            if detection.is_none() {
                gesture = "шукаю руку…";
            } else {
                gesture = "не бачу руку";
            }
        }

        let state = if active {
            "АКТИВНО"
        } else {
            "НЕАКТИВНО"
        };
        if let Some(error) = input.cursor.take_error() {
            status = error;
            status_until = now + Duration::from_secs(5);
        }
        let shown_status = (now < status_until).then_some(status.as_str());
        draw_hud(
            &mut frame,
            state,
            gesture,
            &tracker_debug,
            fps,
            shown_status,
            edge_x,
            edge_y,
        );
        highgui::imshow("Hand Control Rust", &frame).map_err(|e| format!("Помилка прев’ю: {e}"))?;
        let key = highgui::wait_key(1).map_err(|e| e.to_string())? & 0xff;
        if key == b'q' as i32 || key == 27 {
            break;
        }
        if key == b' ' as i32 {
            active = !active;
            open_since = None;
            fist_since = None;
            smoothed = None;
            if !active && dragging {
                let _ = input.left_up();
                dragging = false;
            }
            status = if active {
                "Керування увімкнено з клавіатури"
            } else {
                "Керування призупинено"
            }
            .into();
            status_until = now + Duration::from_secs(2);
        }
    }

    if dragging {
        let _ = input.left_up();
    }
    cam.release().ok();
    highgui::destroy_all_windows().ok();
    Ok(())
}
