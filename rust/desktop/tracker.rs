mod region;

use crate::{
    gesture::Observation,
    models::Models,
    points::{Hand, Point},
};
use anyhow::{Context, Result, anyhow, bail};
use burn::prelude::Device;
use image::RgbImage;
use std::{
    panic::{self, AssertUnwindSafe},
    sync::{Arc, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use vtube_trackers::{Detection, HandDetector, HandLandmarker};

pub const INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 24);

struct Pipeline {
    detector: HandDetector,
    landmarker: HandLandmarker,
    region: Option<Detection>,
}

impl Pipeline {
    fn new(files: &Models, gpu: bool) -> Self {
        let device = match gpu {
            #[cfg(feature = "gpu")]
            true => Device::wgpu(burn::prelude::DeviceKind::DefaultDevice),
            _ => Device::flex(),
        };
        Self {
            detector: HandDetector::new(&files.detector, &device),
            landmarker: HandLandmarker::new(&files.landmarks, &device),
            region: None,
        }
    }

    fn detect(&mut self, image: &RgbImage) -> Result<Option<Hand>> {
        // A successful landmark prediction already provides the next region.
        // Re-run the palm detector only after tracking is lost.
        let region = if let Some(last) = self.region.take() {
            last
        } else {
            let palms = self
                .detector
                .run_detection(image, Some(0.50), Some(0.30))
                .map_err(|e| anyhow!("Детектор долоні: {e}"))?;
            let Some(best) = palms
                .into_iter()
                .max_by(|a, b| a.confidence.total_cmp(&b.confidence))
                .and_then(region::palm)
            else {
                return Ok(None);
            };
            best
        };
        let results = self
            .landmarker
            .run_detection(image, &[region])
            .map_err(|e| anyhow!("Модель точок руки: {e}"))?;
        let Some((detected, _handedness)) = results.into_iter().next() else {
            return Ok(None);
        };
        if !detected.confidence.is_finite()
            || detected.confidence < 0.40
            || !detected.width.is_finite()
            || detected.width < 1.0
            || !detected.rotation_theta.is_finite()
        {
            return Ok(None);
        }
        let hand = normalize(&detected.screen_landmarks, image.width(), image.height());
        if hand.is_some() && detected.confidence >= 0.45 {
            self.region = region::tracking(detected);
        }
        Ok(hand)
    }
}

fn normalize(raw: &[[f32; 3]], width: u32, height: u32) -> Option<Hand> {
    if raw.len() != 21 || width == 0 || height == 0 {
        return None;
    }
    let mut points = [Point::default(); 21];
    for (point, &[x, y, _]) in points.iter_mut().zip(raw) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        point.x = f64::from(x) / f64::from(width);
        point.y = f64::from(y) / f64::from(height);
    }
    Some(points)
}

pub struct ResultFrame {
    pub sample: Observation,
    pub fps: f64,
    pub backend: &'static str,
}

#[derive(Default)]
struct Mailbox {
    next: Option<RgbImage>,
    result: Option<ResultFrame>,
}

type Shared = Arc<Mutex<Mailbox>>;

fn worker(
    files: Models,
    cpu: bool,
    start: Instant,
    shared: Shared,
    signal: mpsc::Receiver<()>,
) -> Result<()> {
    let mut previous = None;
    let mut gpu = cfg!(feature = "gpu") && !cpu;
    let mut pipeline = None;
    while signal.recv().is_ok() {
        let Some(image) = shared
            .lock()
            .map_err(|_| anyhow!("Збій черги трекера"))?
            .next
            .take()
        else {
            continue;
        };
        let hand = loop {
            // Burn can panic on first inference, not just during WGPU initialization.
            let result = panic::catch_unwind(AssertUnwindSafe(|| {
                pipeline
                    .get_or_insert_with(|| Pipeline::new(&files, gpu))
                    .detect(&image)
            }))
            .unwrap_or_else(|_| Err(anyhow!("Збій обчислень Burn")));
            match result {
                Ok(hand) => break hand,
                Err(err) if gpu => {
                    eprintln!("GPU недоступний ({err:#}), перемикаюсь на CPU");
                    gpu = false;
                    pipeline = None;
                }
                Err(err) => return Err(err.context("Помилка трекера на CPU")),
            }
        };
        let at = start.elapsed();
        let fps = previous.map_or(0.0, |t| 1.0 / at.saturating_sub(t).as_secs_f64().max(0.001));
        previous = Some(at);
        shared
            .lock()
            .map_err(|_| anyhow!("Збій черги трекера"))?
            .result = Some(ResultFrame {
            sample: Observation {
                hand,
                at: at.as_secs_f64(),
            },
            fps,
            backend: if gpu { "GPU" } else { "CPU" },
        });
    }
    Ok(())
}

/// Each slot holds only the newest item. The bounded channel carries wakeups,
/// not frames, so a slow GPU cannot queue seconds of old video.
pub struct Tracker {
    shared: Shared,
    wake: Option<mpsc::SyncSender<()>>,
    thread: Option<JoinHandle<Result<()>>>,
}

impl Tracker {
    pub fn spawn(files: Models, cpu: bool, start: Instant) -> Result<Self> {
        let shared = Shared::default();
        let state = Arc::clone(&shared);
        let (wake, rx) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("hand-tracker".into())
            .stack_size(32 * 1024 * 1024)
            .spawn(move || worker(files, cpu, start, state, rx))?;
        Ok(Self {
            shared,
            wake: Some(wake),
            thread: Some(thread),
        })
    }

    pub fn submit(&self, image: RgbImage) -> Result<()> {
        self.shared
            .lock()
            .map_err(|_| anyhow!("Збій черги трекера"))?
            .next = Some(image);
        // A full channel means the worker is already going to read this slot.
        if let Some(tx) = &self.wake {
            let _ = tx.try_send(());
        }
        Ok(())
    }

    pub fn poll(&mut self) -> Result<Option<ResultFrame>> {
        if self.thread.as_ref().is_some_and(|t| t.is_finished()) {
            let t = self.thread.take().context("Трекер зупинено")?;
            t.join()
                .map_err(|_| anyhow!("Аварійне завершення трекера"))??;
            bail!("Трекер зупинено");
        }
        Ok(self
            .shared
            .lock()
            .map_err(|_| anyhow!("Збій черги трекера"))?
            .result
            .take())
    }
}

impl Drop for Tracker {
    fn drop(&mut self) {
        if let Ok(mut mailbox) = self.shared.lock() {
            mailbox.next = None;
        }
        self.wake.take();
        if let Some(worker) = self.thread.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalizes_each_axis_and_rejects_malformed_landmarks() {
        let mut raw = [[160.0, 120.0, 0.0]; 21];
        let point = normalize(&raw, 320, 240).unwrap()[8];
        assert_eq!((point.x, point.y), (0.5, 0.5));
        assert!(normalize(&raw[..20], 320, 240).is_none());
        raw[4][0] = f32::NAN;
        assert!(normalize(&raw, 320, 240).is_none());
    }
}
