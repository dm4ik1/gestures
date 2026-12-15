mod camera;
mod view;

use crate::{
    gesture::{Action, Gestures, Screen},
    input::Input,
    models::Models,
    tracker::{INTERVAL, Tracker},
};
use anyhow::{Result, bail, ensure};
pub(super) use camera::as_rgb;
use std::{
    env,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::RecvTimeoutError,
    },
    time::{Duration, Instant},
};
use view::{Stats, Window};

pub fn run(preview: bool, cpu: bool) -> Result<()> {
    let settings = camera::Settings::from_env()?;
    ensure!(
        env::var_os("WAYLAND_DISPLAY").is_some() || env::var_os("DISPLAY").is_some(),
        "Немає графічного сеансу. Для тесту без вікна використай --check"
    );
    let files = Models::load()?;
    let start = Instant::now();
    // Drop the controller before joining the tracker even when inference is slow.
    let mut tracker = Tracker::spawn(files, cpu, start)?;
    let mut input = if preview { None } else { Some(Input::open()?) };
    let screen = input.as_ref().map_or(
        Screen {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
        |input| input.screen,
    );
    let mut gestures = Gestures::new(screen);
    let camera = camera::start(settings)?;
    let window = Window::open()?;
    let stopped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stopped);
    ctrlc::set_handler(move || flag.store(true, Ordering::Relaxed))?;
    let mut frame = None;
    let mut last_video = start.elapsed();
    let mut submitted = None;
    let mut detected = 0.0;
    let mut stats = Stats {
        backend: "Ініціалізація…",
        ..Default::default()
    };
    let mut notice = ("", Duration::ZERO);
    while !stopped.load(Ordering::Relaxed) {
        match camera.recv_timeout(Duration::from_millis(60)) {
            Ok(result) => {
                let current = result?;
                let now = start.elapsed();
                if frame.is_some() {
                    let fps = 1.0 / now.saturating_sub(last_video).as_secs_f64().max(0.001);
                    stats.ui = if stats.ui == 0.0 {
                        fps
                    } else {
                        0.8 * stats.ui + 0.2 * fps
                    };
                }
                last_video = now;
                if submitted.is_none_or(|t| now.saturating_sub(t) >= INTERVAL) {
                    tracker.submit(as_rgb(&current)?)?;
                    submitted = Some(now);
                }
                frame = Some(current);
            }
            Err(RecvTimeoutError::Timeout)
                if start.elapsed().saturating_sub(last_video) < Duration::from_secs(3) => {}
            Err(_) => bail!("Камера не надсилає кадри"),
        }
        let result = tracker.poll()?.map(|result| {
            stats.tracker = result.fps;
            stats.backend = result.backend;
            detected = result.sample.at;
            result.sample
        });
        let now = start.elapsed();
        if now.as_secs_f64() - detected > crate::gesture::STALE {
            stats.tracker = 0.0;
        }
        let actions = gestures.step(now.as_secs_f64(), result);
        if actions.contains(&Action::SuperA) {
            notice = (
                if preview {
                    "Розпізнано Super+A (тест)"
                } else {
                    "Super+A"
                },
                now + Duration::from_millis(2500),
            );
        }
        if let Some(input) = &mut input {
            input.send(actions)?;
        }
        if let Some(frame) = &frame {
            let message = if now < notice.1 { notice.0 } else { "" };
            window.show(frame, &gestures, &stats, preview, message)?;
        }
        match window.key()? {
            27 | 113 | 81 => break,
            32 => {
                let release = gestures.toggle();
                if let Some(input) = &mut input {
                    input.send(release)?;
                }
                notice = ("", Duration::ZERO);
            }
            _ => (),
        }
    }
    Ok(())
}
