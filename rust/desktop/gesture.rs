//! Deterministic gesture state. Only new tracker samples advance gesture timers;
//! the preview can still smooth the cursor between two samples.
use crate::points::{Hand, Point, fingers_up};
use serde::Deserialize;

pub const EDGE: f64 = 0.12;
const SCREEN_MARGIN: f64 = 0.04;
const SMOOTHING: f64 = 0.16;
const PRESS: f64 = 0.030;
const RELEASE: f64 = 0.068;
pub const STALE: f64 = 0.35;
const CLICK_COOLDOWN: f64 = 0.35;

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Screen {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Screen {
    pub fn valid(self) -> bool {
        self.width >= 3
            && self.height >= 3
            && self.x.checked_add(self.width).is_some()
            && self.y.checked_add(self.height).is_some()
    }

    fn target(self, point: Point) -> Point {
        fn axis(p: f64, origin: i32, size: i32) -> f64 {
            let size = f64::from(size);
            let origin = f64::from(origin);
            let usable = (size - 2.0 * SCREEN_MARGIN * size).max(1.0);
            let relative = (p.clamp(EDGE, 1.0 - EDGE) - EDGE) / (1.0 - 2.0 * EDGE);
            (origin + SCREEN_MARGIN * size + relative * usable)
                .clamp(origin + 1.0, origin + size - 2.0)
        }
        Point {
            x: axis(point.x, self.x, self.width),
            y: axis(point.y, self.y, self.height),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Move(i32, i32),
    LeftDown,
    LeftUp,
    Scroll(i32),
    SuperA,
}

#[derive(Default)]
struct Hold(Option<f64>);

impl Hold {
    fn held(&mut self, applies: bool, now: f64, ms: u32) -> bool {
        if !applies {
            self.0 = None;
            return false;
        }
        now - *self.0.get_or_insert(now) >= f64::from(ms) / 1_000.0
    }
}

#[derive(Default)]
struct Timers {
    palm: Hold,
    fist: Hold,
    press: Hold,
    release: Hold,
    scroll: Hold,
    scroll_anchor: Option<f64>,
    three: Hold,
    rearm: Hold,
}

pub struct Observation {
    pub hand: Option<Hand>,
    /// Monotonic seconds, the same timebase as `Gestures::step`.
    pub at: f64,
}

pub struct Gestures {
    screen: Screen,
    pub active: bool,
    dragging: bool,
    cursor: Option<Point>,
    last_click: Option<f64>,
    last_hotkey: Option<f64>,
    hotkey_armed: bool,
    timers: Timers,
    hand: Option<Hand>,
    seen: f64,
    pub label: &'static str,
}

impl Gestures {
    pub fn new(screen: Screen) -> Self {
        Self {
            screen,
            active: false,
            dragging: false,
            cursor: None,
            last_click: None,
            last_hotkey: None,
            hotkey_armed: true,
            timers: Timers::default(),
            hand: None,
            seen: 0.0,
            label: "Покажіть руку",
        }
    }

    pub fn hand(&self) -> Option<&Hand> {
        self.hand.as_ref()
    }

    pub fn release(&mut self) -> Option<Action> {
        std::mem::take(&mut self.dragging).then_some(Action::LeftUp)
    }

    pub fn toggle(&mut self) -> Option<Action> {
        self.active = !self.active;
        self.timers = Timers::default();
        if self.active { None } else { self.release() }
    }

    fn pointer(&mut self, mut point: Point) -> Action {
        point = self.screen.target(point);
        if let Some(prev) = self.cursor {
            point.x = prev.x + (point.x - prev.x) * SMOOTHING;
            point.y = prev.y + (point.y - prev.y) * SMOOTHING;
        }
        self.cursor = Some(point);
        Action::Move(point.x as i32, point.y as i32)
    }

    /// `None` means no new result. `Some` with no hand means tracking was lost.
    pub fn step(&mut self, now: f64, sample: Option<Observation>) -> Vec<Action> {
        let mut actions = Vec::new();
        let fresh = sample.is_some();
        if let Some(sample) = sample {
            self.hand = sample.hand;
            self.seen = sample.at;
        }
        if now - self.seen > STALE {
            self.hand = None;
        }
        self.label = "Покажіть руку";
        let Some(hand) = self.hand else {
            let rearm = std::mem::take(&mut self.timers.rearm);
            self.timers = Timers {
                rearm,
                ..Timers::default()
            };
            let can_rearm = self.timers.rearm.held(true, now, 250);
            if let Some(up) = self.release() {
                actions.push(up);
            } else if can_rearm {
                self.hotkey_armed = true;
            }
            return actions;
        };
        let fingers = fingers_up(&hand);
        let palm = fingers == [true; 4];
        let fist = fingers == [false; 4];
        let two = fingers == [true, true, false, false];
        let three = fingers == [true, true, true, false];
        let pinch = hand[4].distance(hand[8]);
        if fresh {
            if self.timers.palm.held(palm, now, 650) && !self.active {
                self.active = true;
                self.cursor = None;
            }
            if self.timers.fist.held(fist, now, 650) && self.active {
                self.active = false;
                actions.extend(self.release());
            }
        }
        if !self.active {
            self.label = "Пауза";
            return actions;
        }
        self.label = match fingers {
            [true, true, true, true] => "Долоня",
            [false, false, false, false] => "Кулак",
            [true, true, false, false] => "Два пальці",
            [true, true, true, false] => "Три пальці",
            _ => "Руку знайдено",
        };
        let use_midpoint = pinch < RELEASE || self.dragging;
        if (fingers[0] || use_midpoint) && !palm && !fist && (self.dragging || !(two || three)) {
            let point = if use_midpoint {
                Point {
                    x: (hand[4].x + hand[8].x) / 2.0,
                    y: (hand[4].y + hand[8].y) / 2.0,
                }
            } else {
                hand[8]
            };
            actions.push(self.pointer(point));
            self.label = if self.dragging {
                "Перетягування"
            } else {
                "Рух курсора"
            };
        }
        if fresh {
            self.pinch(now, pinch, &mut actions);
            self.scroll(
                now,
                two && pinch >= RELEASE,
                (hand[8].y + hand[12].y) / 2.0,
                &mut actions,
            );
            self.hotkey(now, three, &mut actions);
        }
        actions
    }

    fn pinch(&mut self, now: f64, distance: f64, actions: &mut Vec<Action>) {
        let press = self.timers.press.held(distance < PRESS, now, 140);
        let release = self
            .timers
            .release
            .held(self.dragging && distance > RELEASE, now, 100);
        if press && !self.dragging && self.last_click.is_none_or(|t| now - t >= CLICK_COOLDOWN) {
            actions.push(Action::LeftDown);
            self.dragging = true;
            self.last_click = Some(now);
            self.label = "Перетягування";
        } else if release {
            actions.extend(self.release());
            self.timers.release = Hold::default();
            self.label = "Клік завершено";
        }
    }

    fn scroll(&mut self, now: f64, pose: bool, y: f64, actions: &mut Vec<Action>) {
        if !self.timers.scroll.held(pose, now, 180) {
            if !pose {
                self.timers.scroll_anchor = None;
            }
            return;
        }
        let anchor = self.timers.scroll_anchor.get_or_insert(y);
        let delta = *anchor - y;
        if delta.abs() >= 0.012 {
            let ticks = (delta * 60.0 * 0.8).round_ties_even().clamp(-3.0, 3.0) as i32;
            actions.push(Action::Scroll(if ticks == 0 {
                delta.signum() as i32
            } else {
                ticks
            }));
            *anchor = y;
        }
        self.label = "Прокрутка";
    }

    fn hotkey(&mut self, now: f64, pose: bool, actions: &mut Vec<Action>) {
        if self.timers.rearm.held(!pose, now, 250) {
            self.hotkey_armed = true;
        }
        if self.timers.three.held(pose, now, 450)
            && self.hotkey_armed
            && self.last_hotkey.is_none_or(|t| now - t > 1.2)
        {
            actions.push(Action::SuperA);
            self.hotkey_armed = false;
            self.last_hotkey = Some(now);
            self.label = "Super+A";
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::reference_time;
    const SCREEN: Screen = Screen {
        x: 0,
        y: 0,
        width: 1000,
        height: 500,
    };
    fn frame(g: &mut Gestures, ms: u64, n: usize, gap: f64) -> Vec<Action> {
        let mut hand = [Point { x: 0.5, y: 0.5 }; 21];
        for tip in [8, 12, 16, 20].into_iter().take(n) {
            hand[tip - 2].y = 0.6;
        }
        hand[4].x -= gap;
        let at = reference_time(ms);
        g.step(
            at,
            Some(Observation {
                at,
                hand: Some(hand),
            }),
        )
    }
    #[test]
    fn exact_hold_and_release_thresholds() {
        let mut g = Gestures::new(SCREEN);
        frame(&mut g, 0, 4, 0.2);
        frame(&mut g, 649, 4, 0.2);
        assert!(!g.active);
        frame(&mut g, 650, 4, 0.2);
        assert!(g.active);
        frame(&mut g, 700, 1, 0.02);
        assert!(!frame(&mut g, 839, 1, 0.02).contains(&Action::LeftDown));
        assert!(frame(&mut g, 840, 1, 0.02).contains(&Action::LeftDown));
        frame(&mut g, 900, 1, 0.1);
        frame(&mut g, 980, 1, 0.05);
        assert!(!frame(&mut g, 1020, 1, 0.1).contains(&Action::LeftUp));
        assert!(frame(&mut g, 1120, 1, 0.1).contains(&Action::LeftUp));
        assert_eq!(g.release(), None);
    }
    #[test]
    fn repeated_frames_do_not_press_or_send_hotkeys() {
        let mut g = Gestures::new(SCREEN);
        g.toggle();
        frame(&mut g, 10, 1, 0.01);
        assert!(
            !g.step(reference_time(160), None)
                .contains(&Action::LeftDown)
        );
        frame(&mut g, 200, 3, 0.1);
        assert!(g.step(reference_time(670), None).is_empty());
        assert!(frame(&mut g, 710, 3, 0.1).is_empty());
        assert_eq!(frame(&mut g, 1160, 3, 0.1), [Action::SuperA]);
        assert!(frame(&mut g, 3000, 3, 0.1).is_empty());
    }
    #[test]
    fn negative_screen_and_out_of_frame_coordinates() {
        let screen = Screen { x: -1000, ..SCREEN };
        let p = screen.target(Point { x: 1.9, y: -0.1 });
        assert_eq!((p.x, p.y), (-40.0, 20.0));
    }
}
