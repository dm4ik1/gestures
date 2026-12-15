use crate::gesture::{EDGE, Gestures};
use anyhow::Result;
use cairo::{Context, FontSlant, FontWeight, Format, ImageSurface};
use opencv::{core::Mat, highgui, imgproc, prelude::*};
use std::f64::consts::TAU;

const TITLE: &str = "Керування жестами";
const WIDTH: i32 = 720;
const TOP: i32 = 66;
const FOOTER: i32 = 118;
const LINKS: [(usize, usize); 21] = [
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

type Color = (f64, f64, f64);
const WHITE: Color = (0.94, 0.97, 1.0);
const MUTED: Color = (0.65, 0.73, 0.82);
const GREEN: Color = (0.37, 0.92, 0.72);
const AMBER: Color = (1.0, 0.76, 0.38);

fn text(c: &Context, x: f64, y: f64, size: f64, color: Color, s: &str) -> Result<()> {
    c.set_source_rgb(color.0, color.1, color.2);
    c.set_font_size(size);
    c.move_to(x, y);
    c.show_text(s)?;
    Ok(())
}

#[derive(Default)]
pub struct Stats {
    pub ui: f64,
    pub tracker: f64,
    pub backend: &'static str,
}

fn render(
    frame: &Mat,
    state: &Gestures,
    fps: &Stats,
    preview: bool,
    message: &str,
) -> Result<ImageSurface> {
    let (w, h) = (frame.cols(), frame.rows());
    let scale = (f64::from(WIDTH) / f64::from(w)).min(540.0 / f64::from(h));
    let video_height = (f64::from(h) * scale).round() as i32;
    let bottom = TOP + video_height;
    let surface = ImageSurface::create(Format::Rgb24, WIDTH, bottom + FOOTER)?;
    let c = Context::new(&surface)?;
    c.set_source_rgb(0.055, 0.082, 0.12);
    c.paint()?;
    // Cairo Rgb24 is BGRx on little-endian Linux; this conversion uses OpenCV's SIMD.
    let mut bgra = Mat::default();
    imgproc::cvt_color_def(frame, &mut bgra, imgproc::COLOR_BGR2BGRA)?;
    let video =
        ImageSurface::create_for_data(bgra.data_bytes()?.to_vec(), Format::Rgb24, w, h, w * 4)?;
    c.save()?;
    c.translate(
        (f64::from(WIDTH) - f64::from(w) * scale) / 2.0,
        f64::from(TOP),
    );
    c.scale(scale, scale);
    c.rectangle(0.0, 0.0, w.into(), h.into());
    c.clip();
    c.set_source_surface(&video, 0.0, 0.0)?;
    c.paint()?;
    let (w, h) = (f64::from(w), f64::from(h));
    c.set_source_rgba(1.0, 1.0, 1.0, 0.64);
    c.set_line_width(1.5 / scale);
    c.rectangle(
        w * EDGE,
        h * EDGE,
        w * (1.0 - 2.0 * EDGE),
        h * (1.0 - 2.0 * EDGE),
    );
    c.stroke()?;
    if let Some(hand) = state.hand() {
        c.set_line_width(3.0 / scale);
        c.set_source_rgb(GREEN.0, GREEN.1, GREEN.2);
        for (a, b) in LINKS {
            c.move_to(hand[a].x * w, hand[a].y * h);
            c.line_to(hand[b].x * w, hand[b].y * h);
        }
        c.stroke()?;
        for p in hand {
            c.arc(p.x * w, p.y * h, 4.0 / scale, 0.0, TAU);
            c.set_source_rgb(1.0, 0.48, 0.32);
            c.fill()?;
        }
    }
    c.restore()?;
    c.select_font_face("DejaVu Sans", FontSlant::Normal, FontWeight::Bold);
    let tint = if state.active { GREEN } else { AMBER };
    let mode = match (preview, state.active) {
        (true, true) => "Тест жестів",
        (true, false) => "Тест · пауза",
        (false, true) => "Активно",
        (false, false) => "Пауза",
    };
    c.arc(26.0, 24.0, 5.0, 0.0, TAU);
    c.set_source_rgb(tint.0, tint.1, tint.2);
    c.fill()?;
    text(&c, 41.0, 30.0, 18.0, tint, mode)?;
    text(&c, 214.0, 30.0, 18.0, WHITE, state.label)?;
    c.select_font_face("DejaVu Sans", FontSlant::Normal, FontWeight::Normal);
    let help = if preview {
        "Лише перегляд · миша й клавіатура вимкнені"
    } else if state.active {
        "Щипок — клік або перетягування"
    } else {
        "Розкрий долоню на 0,65 с або натисни пробіл"
    };
    text(
        &c,
        21.0,
        52.0,
        14.0,
        MUTED,
        if message.is_empty() { help } else { message },
    )?;
    text(
        &c,
        502.0,
        28.0,
        14.0,
        WHITE,
        &format!("Камера {:>2.0}   Трекер {:>2.0} FPS", fps.ui, fps.tracker),
    )?;
    text(
        &c,
        502.0,
        51.0,
        13.0,
        MUTED,
        &format!("{w:.0} × {h:.0}    {}", fps.backend),
    )?;
    let b = f64::from(bottom);
    for (i, (label, desc)) in [
        ("Один палець", "Курсор"),
        ("Два пальці", "Прокрутка"),
        ("Три пальці", "Super+A"),
        ("Щипок", "Клік / тягнути"),
    ]
    .iter()
    .enumerate()
    {
        let x = 21.0 + 174.0 * i as f64;
        text(&c, x, b + 28.0, 15.0, WHITE, label)?;
        text(&c, x, b + 51.0, 14.0, MUTED, desc)?;
    }
    c.set_source_rgba(1.0, 1.0, 1.0, 0.14);
    c.rectangle(21.0, b + 70.0, 678.0, 1.0);
    c.fill()?;
    text(
        &c,
        21.0,
        b + 99.0,
        14.0,
        MUTED,
        "Долоня — старт     Кулак — пауза     Пробіл — пауза / далі     Q або Esc — вихід",
    )?;
    Ok(surface)
}

pub struct Window;
impl Window {
    pub fn open() -> Result<Self> {
        highgui::named_window(TITLE, highgui::WINDOW_NORMAL | highgui::WINDOW_GUI_NORMAL)?;
        highgui::resize_window(TITLE, WIDTH, TOP + 540 + FOOTER)?;
        Ok(Self)
    }
    pub fn show(
        &self,
        frame: &Mat,
        state: &Gestures,
        fps: &Stats,
        preview: bool,
        message: &str,
    ) -> Result<()> {
        let mut surface = render(frame, state, fps, preview, message)?;
        let height = surface.height();
        let bytes = surface.data()?;
        let row = Mat::from_slice(&bytes)?;
        let image = row.reshape(4, height)?;
        highgui::imshow(TITLE, &image)?;
        Ok(())
    }
    pub fn key(&self) -> Result<i32> {
        let key = highgui::wait_key(1)?;
        if highgui::get_window_property(TITLE, highgui::WND_PROP_VISIBLE).unwrap_or(0.0) < 1.0 {
            return Ok(27);
        }
        Ok(key & 0xff)
    }
}
impl Drop for Window {
    fn drop(&mut self) {
        let _ = highgui::destroy_window(TITLE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gesture::Screen;
    use opencv::core::{CV_8UC3, Scalar};
    #[test]
    fn draws_ukrainian_preview_without_display() -> Result<()> {
        let frame = Mat::new_rows_cols_with_default(240, 320, CV_8UC3, Scalar::all(0.0))?;
        let state = Gestures::new(Screen {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        });
        let mut surface = render(&frame, &state, &Stats::default(), true, "")?;
        assert_eq!(surface.height(), 724);
        assert!(
            surface.data()?[..WIDTH as usize * 4 * TOP as usize]
                .as_chunks::<4>()
                .0
                .iter()
                .any(|b| b[1] > 160)
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires X11 or Wayland, also works under xvfb-run"]
    fn preview_window() -> Result<()> {
        let window = Window::open()?;
        let frame = Mat::new_rows_cols_with_default(240, 320, CV_8UC3, Scalar::all(0.0))?;
        let state = Gestures::new(Screen {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        });
        window.show(&frame, &state, &Stats::default(), true, "")?;
        assert_ne!(window.key()?, 27);
        Ok(())
    }
}
