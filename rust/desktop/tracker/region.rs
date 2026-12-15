//! MediaPipe Tasks v0.10.21 uses different crops from vtube-trackers 1.0.1.
//! Work in source pixels; rotation_theta turns the hand upright for inference.
use vtube_trackers::Detection;

// Undo vtube-trackers' translation by half the wrist-to-middle vector and
// its 3x expansion, then apply MediaPipe's translation in palm coordinates.
pub fn palm(mut d: Detection) -> Option<Detection> {
    let [wrist, _, middle, ..] = d.screen_landmarks.as_slice() else {
        return None;
    };
    let (w, h) = (d.width / 3.0, d.height / 3.0);
    let (sin, cos) = d.rotation_theta.sin_cos();
    d.x_center -= 0.5 * (middle[0] - wrist[0] + h * sin);
    d.y_center -= 0.5 * (middle[1] - wrist[1] + h * cos);
    square(d, 2.6 * w.max(h))
}

// Moving fingertips should not rotate or resize the next frame's crop.
// Use the wrist, thumb joints and the four MCP/PIP pairs instead.
pub fn tracking(mut d: Detection) -> Option<Detection> {
    let p = &d.screen_landmarks;
    if p.len() != 21 {
        return None;
    }
    let axis = |i: usize| (p[5][i] + 2.0 * p[9][i] + p[13][i]) * 0.25 - p[0][i];
    let theta = -axis(0).atan2(-axis(1));
    let (sin, cos) = theta.sin_cos();
    let (mut left, mut top) = (f32::INFINITY, f32::INFINITY);
    let (mut right, mut bottom) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for i in [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18] {
        let [x, y, _] = p[i];
        let u = cos * x - sin * y;
        let v = sin * x + cos * y;
        left = left.min(u);
        right = right.max(u);
        top = top.min(v);
        bottom = bottom.max(v);
    }
    let height = bottom - top;
    let u = (left + right) * 0.5;
    let v = (top + bottom) * 0.5 - 0.1 * height;
    d.x_center = cos * u + sin * v;
    d.y_center = cos * v - sin * u;
    d.rotation_theta = theta;
    square(d, 2.0 * height.max(right - left))
}

fn square(mut d: Detection, edge: f32) -> Option<Detection> {
    if edge < 1.0
        || ![edge, d.x_center, d.y_center, d.rotation_theta]
            .into_iter()
            .all(f32::is_finite)
    {
        return None;
    }
    d.width = edge;
    d.height = edge;
    d.aspect_ratio = 1.0;
    Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn upright() -> Detection {
        let mut points = vec![[120.0, 60.0, 0.0]; 21];
        points[0][1] = 100.0;
        points[5][0] = 95.0;
        points[13][0] = 145.0;
        points[8][1] = -50.0;
        Detection {
            x_center: 120.0,
            y_center: 60.0,
            width: 180.0,
            height: 150.0,
            confidence: 0.99,
            rotation_theta: 0.0,
            aspect_ratio: 1.0,
            screen_landmarks: points,
            metric_landmarks: vec![],
        }
    }
    #[test]
    fn from_detector() {
        let mut d = upright();
        d.screen_landmarks[2][1] = 60.0;
        let r = palm(d).unwrap();
        assert_eq!(
            (r.x_center, r.y_center, r.width, r.height),
            (120.0, 55.0, 156.0, 156.0)
        );
    }
    #[test]
    fn ignores_fingertips_and_respects_rotation() {
        let mut d = upright();
        let r = tracking(d.clone()).unwrap();
        assert_eq!((r.x_center, r.y_center, r.width), (120.0, 76.0, 100.0));
        for p in &mut d.screen_landmarks {
            (p[0], p[1]) = (200.0 - p[1], p[0]);
        }
        let r = tracking(d).unwrap();
        assert!((r.x_center - 124.0).abs() < 0.001 && (r.y_center - 120.0).abs() < 0.001);
        assert!((r.rotation_theta + std::f32::consts::FRAC_PI_2).abs() < 0.001);
    }
}
