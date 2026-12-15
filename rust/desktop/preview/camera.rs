use anyhow::{Context, Result, bail, ensure};
use image::RgbImage;
use opencv::{
    core::{self, Mat},
    imgproc,
    prelude::*,
    videoio,
};
use std::{
    env,
    sync::mpsc::{self, Receiver, TrySendError},
    thread,
};

fn setting(name: &str, default: i32) -> Result<i32> {
    let Ok(value) = env::var(name) else {
        return Ok(default);
    };
    let number = value
        .trim()
        .parse::<i32>()
        .with_context(|| format!("{name}: потрібне ціле число"))?;
    ensure!(number >= 0, "{name} не може бути від’ємним");
    Ok(number)
}

fn read(camera: &mut videoio::VideoCapture) -> Result<Mat> {
    let mut raw = Mat::default();
    if !camera.read(&mut raw)? || raw.empty() {
        bail!("Втрачено відео з камери");
    }
    let mut mirrored = Mat::default();
    core::flip(&raw, &mut mirrored, 1)?;
    Ok(mirrored)
}

pub struct Settings {
    id: i32,
    width: i32,
    height: i32,
}

impl Settings {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            id: setting("HAND_CAMERA", 0)?,
            width: setting("HAND_WIDTH", 320)?.max(160),
            height: setting("HAND_HEIGHT", 240)?.max(120),
        })
    }
}

pub fn start(settings: Settings) -> Result<Receiver<Result<Mat>>> {
    let Settings { id, width, height } = settings;
    let mut camera = match videoio::VideoCapture::new(id, videoio::CAP_V4L2) {
        Ok(cam) if cam.is_opened()? => cam,
        _ => videoio::VideoCapture::new(id, videoio::CAP_ANY)?,
    };
    ensure!(
        camera.is_opened()?,
        "Камера {id} недоступна. Перевір доступ до камери або зміни HAND_CAMERA"
    );
    let mjpg = videoio::VideoWriter::fourcc('M', 'J', 'P', 'G')?;
    for (key, value) in [
        (videoio::CAP_PROP_FOURCC, mjpg),
        (videoio::CAP_PROP_FRAME_WIDTH, width),
        (videoio::CAP_PROP_FRAME_HEIGHT, height),
        (videoio::CAP_PROP_FPS, 30),
        (videoio::CAP_PROP_BUFFERSIZE, 1),
    ] {
        // Drivers do not all support every hint. Use the actual returned frame size.
        let _ = camera.set(key, f64::from(value));
    }
    eprintln!(
        "Камера {id}: {}×{}",
        camera.get(videoio::CAP_PROP_FRAME_WIDTH)?,
        camera.get(videoio::CAP_PROP_FRAME_HEIGHT)?
    );
    // Never block the UI or mouse release on a stalled driver. At most one frame waits.
    let (tx, rx) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("camera".into())
        .spawn(move || {
            loop {
                match read(&mut camera) {
                    Ok(frame) => {
                        if let Err(TrySendError::Disconnected(_)) = tx.try_send(Ok(frame)) {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        })?;
    Ok(rx)
}

pub fn as_rgb(frame: &Mat) -> Result<RgbImage> {
    let mut rgb = Mat::default();
    imgproc::cvt_color_def(frame, &mut rgb, imgproc::COLOR_BGR2RGB)?;
    RgbImage::from_raw(
        rgb.cols() as u32,
        rgb.rows() as u32,
        rgb.data_bytes()?.to_vec(),
    )
    .context("Некоректний кадр RGB")
}
