"""Exercise Python functions with real MediaPipe points (reference venv only)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hand_control import distance, fingers_up
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

for n in range(5):
    points = [NormalizedLandmark(x=0.25, y=0.5) for _ in range(21)]
    for tip in [8, 12, 16, 20][:n]:
        points[tip].y = 0.25
    assert fingers_up(points) == tuple(i < n for i in range(4))
    assert distance(points[4], points[8]) == (0.25 if n else 0.0)
assert distance(NormalizedLandmark(x=0.0, y=0.0), NormalizedLandmark(x=0.3, y=0.4)) == 0.5
