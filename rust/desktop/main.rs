#![forbid(unsafe_code)]
mod gesture;
mod input;
mod models;
mod points;
mod preview;
mod replay;
mod tracker;

use anyhow::{Context, Result, bail, ensure};
use models::Models;
use std::{
    env, io,
    path::Path,
    process::ExitCode,
    thread,
    time::{Duration, Instant},
};
use tracker::Tracker;

const HELP: &str = "Керування жестами • Rust
  hand-control                    Вебкамера й керування (KDE Wayland / Hyprland)
  hand-control --preview          Камера без керування мишею та клавіатурою
  hand-control --check [фото]     Тест трекера на JPEG/PNG або порожньому кадрі
  hand-control replay             Тест жестів із JSON через stdin, без камери
  hand-control --help             Довідка

HAND_BACKEND=auto|gpu|cpu   HAND_CAMERA=0   HAND_WIDTH=320   HAND_HEIGHT=240
Пробіл — пауза/продовження. Q / Esc — вийти.";

fn cpu_only() -> Result<bool> {
    match env::var("HAND_BACKEND")
        .unwrap_or_default()
        .to_lowercase()
        .as_str()
    {
        "" | "auto" | "gpu" => Ok(false),
        "cpu" => Ok(true),
        _ => bail!("HAND_BACKEND: очікується auto, gpu або cpu"),
    }
}

fn check(path: Option<&Path>) -> Result<()> {
    let cpu = cpu_only()?;
    let image = match path {
        Some(path) => {
            use opencv::{core::Mat, imgcodecs, prelude::MatTraitConst};
            let data = std::fs::read(path)
                .with_context(|| format!("Не вдалося відкрити {}", path.display()))?;
            ensure!(!data.is_empty(), "Порожнє зображення: {}", path.display());
            let frame = imgcodecs::imdecode(&Mat::from_slice(&data)?, imgcodecs::IMREAD_COLOR)?;
            ensure!(
                !frame.empty(),
                "Невідомий формат зображення: {}",
                path.display()
            );
            preview::as_rgb(&frame)?
        }
        None => image::RgbImage::new(320, 240),
    };
    let models = Models::load()?;
    let start = Instant::now();
    let mut tracker = Tracker::spawn(models, cpu, start)?;
    // The second frame exercises the landmark-based tracking path, not only palm detection.
    for i in 1..=2 {
        let sent = Instant::now();
        tracker.submit(image.clone())?;
        let result = loop {
            if let Some(result) = tracker.poll()? {
                break result;
            }
            thread::sleep(Duration::from_millis(5));
        };
        let hand = result.sample.hand;
        let details = match hand {
            Some(hand) => {
                let flags = points::fingers_up(&hand).map(|up| if up { '1' } else { '0' });
                let gap = hand[4].distance(hand[8]);
                format!(
                    "точок: {} • пальці: {} • відстань: {gap:.3}",
                    hand.len(),
                    String::from_iter(flags)
                )
            }
            None => "точок: 0".into(),
        };
        println!(
            "{} • кадр {i} • {}×{} • {details} • {} мс",
            result.backend,
            image.width(),
            image.height(),
            sent.elapsed().as_millis()
        );
        if path.is_none() {
            ensure!(hand.is_none(), "Хибне розпізнавання на порожньому кадрі");
        }
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => preview::run(false, cpu_only()?),
        [a] if a == "--preview" => preview::run(true, cpu_only()?),
        [a] if a == "--check" => check(None),
        [a, p] if a == "--check" => check(Some(Path::new(p))),
        [a] if a == "replay" => {
            let input = io::read_to_string(io::stdin())?;
            println!("{}", replay::replay(&input).map_err(anyhow::Error::msg)?);
            Ok(())
        }
        [a] if a == "--help" || a == "-h" => {
            println!("{HELP}");
            Ok(())
        }
        _ => bail!("Невідома команда. Спробуй hand-control --help"),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Помилка: {err:#}");
            ExitCode::FAILURE
        }
    }
}
