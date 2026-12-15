//! Replay the same synthetic observations as the Python reference, without I/O devices.
use crate::{
    gesture::{Action, Gestures, Observation, Screen},
    points::{Hand, Point},
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Session {
    screen: Screen,
    frames: Vec<Frame>,
}

#[derive(Deserialize)]
struct Frame {
    ms: u64,
    key: Option<char>,
    #[serde(default)]
    skip: bool,
    #[serde(default)]
    absent: bool,
    up: Option<usize>,
    x: Option<f64>,
    y: Option<f64>,
    gap: Option<f64>,
}

impl Frame {
    fn hand(&self) -> Result<Option<Hand>, String> {
        if self.absent {
            return Ok(None);
        }
        let up = self.up.filter(|&n| n <= 4).ok_or("up: 0..4")?;
        let point = Point {
            x: self.x.ok_or("x")?,
            y: self.y.ok_or("y")?,
        };
        let mut hand = [point; 21];
        for (i, tip) in [8, 12, 16, 20].into_iter().enumerate() {
            hand[tip - 2].y += if i < up { 0.1 } else { -0.1 };
        }
        hand[4].x -= self.gap.ok_or("gap")?;
        Ok(Some(hand))
    }
}

// Match the monotonic clock in test_gestures.py. Subtracting floating timestamps
// can differ from integer subtraction at the exact boundary of a held gesture.
pub(crate) fn reference_time(ms: u64) -> f64 {
    100.0 + ms as f64 / 1_000.0
}

pub fn replay(input: &str) -> Result<Value, String> {
    let session: Session = serde_json::from_str(input).map_err(|e| e.to_string())?;
    if !session.screen.valid() {
        return Err("Некоректні розміри екрана".into());
    }
    let mut gestures = Gestures::new(session.screen);
    let mut events = Vec::new();
    let mut previous = 0;
    for (i, frame) in session.frames.iter().enumerate() {
        let ms = frame.ms;
        if ms < previous {
            return Err("Час кадрів має зростати".into());
        }
        previous = ms;
        let at = reference_time(ms);
        let sample = if frame.skip {
            None
        } else {
            Some(Observation {
                hand: frame.hand()?,
                at,
            })
        };
        let mut actions = gestures.step(at, sample);
        if frame.key == Some(' ') {
            actions.extend(gestures.toggle());
        }
        let end = matches!(frame.key, Some('q' | '\x1b')) || i + 1 == session.frames.len();
        if end {
            actions.extend(gestures.release());
        }
        events.extend(actions.into_iter().map(|a| match a {
            Action::Move(x, y) => json!([ms, "move", x, y]),
            Action::LeftDown => json!([ms, "left_down"]),
            Action::LeftUp => json!([ms, "left_up"]),
            Action::Scroll(t) => json!([ms, "scroll", t]),
            Action::SuperA => json!([ms, "super_a"]),
        }));
        if end {
            break;
        }
    }
    Ok(Value::Array(events))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clock_precision_at_palm_boundary() {
        let data = r#"{"screen":{"x":0,"y":0,"width":800,"height":600},"frames":[
            {"ms":9016,"up":4,"x":0.5,"y":0.5,"gap":0.1},
            {"ms":9666,"up":4,"x":0.5,"y":0.5,"gap":0.1},
            {"ms":9792,"up":1,"x":0.5,"y":0.5,"gap":0.1}]}"#;
        assert_eq!(replay(data).unwrap(), json!([]));
        assert_eq!(
            replay(&data.replace("9666", "9667")).unwrap(),
            json!([[9792, "move", 400, 300]])
        );
    }

    #[test]
    fn recorded_python_sessions() {
        let mut count = 0;
        for line in include_str!("../research/gestures.jsonl").lines() {
            let case: Value = serde_json::from_str(line).unwrap();
            assert_eq!(replay(line).unwrap(), case["events"], "{}", case["name"]);
            count += 1;
        }
        assert_eq!(count, 9);
    }
}
