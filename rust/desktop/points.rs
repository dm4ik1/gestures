//! Hand landmark geometry, independent of both the tracker and the Python adapter.
#[derive(Clone, Copy, Debug, Default)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

pub type Hand = [Point; 21];

impl Point {
    pub fn distance(self, other: Self) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

pub fn fingers_up(hand: &Hand) -> [bool; 4] {
    [8, 12, 16, 20].map(|tip| hand[tip].y < hand[tip - 2].y - 0.02)
}
