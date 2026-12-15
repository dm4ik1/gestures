"""Run the original Python gesture loop without a camera, network, GUI or desktop input.

From the project root: python3 rust/research/test_gestures.py
Each line of gestures.jsonl is one independent session. Times are ms relative to the
first frame. 'up' counts consecutive raised fingers starting with the index.
The four tips are at (x,y); each PIP is 0.1 below its tip when raised, 0.1
above otherwise. Thumb tip is at (x-gap, y). All coordinates are normalized.
'absent' means a completed detection with no hand, 'skip' no new result.
Key presses happen after the current frame. The last frame ends with Q.
"""
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock, Mock, patch
import json
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]


def session(frames, screen):
    cv, mp = MagicMock(), MagicMock()
    spec = spec_from_file_location('hand_control', ROOT / 'hand_control.py')
    app = module_from_spec(spec)
    with patch.dict(sys.modules, cv2=cv, mediapipe=mp):
        spec.loader.exec_module(app)
    events = []
    controller = Mock(**screen)
    app.HyprlandInput = lambda: controller
    app.hand_model_path = lambda: 'unused.task'
    app.time = Obj(monotonic=lambda: 100.0 + frame['ms'] / 1000.0)
    camera = cv.VideoCapture.return_value
    camera.get.return_value = 320
    sequence = iter(frames)
    frame = None

    def read():
        nonlocal frame
        frame = next(sequence)
        return True, object()

    camera.read.side_effect = read
    cv.flip.return_value.shape = (240, 320, 3)
    cv.waitKey.side_effect = lambda _: ord(frame.get('key', 'q' if frame is frames[-1] else '\0'))
    vision = mp.tasks.vision
    vision.HandLandmarkerOptions.side_effect = lambda **kwargs: Obj(**kwargs)

    def create(options):
        def detect_async(image, timestamp):
            if frame.get('skip'):
                return
            hands = []
            if not frame.get('absent'):
                x, y = frame['x'], frame['y']
                points = [Obj(x=x, y=y) for _ in range(21)]
                for i, tip in enumerate((8, 12, 16, 20)):
                    points[tip - 2].y += 0.1 if i < frame['up'] else -0.1
                points[4].x -= frame['gap']
                hands.append(points)
            options.result_callback(Obj(hand_landmarks=hands), image, timestamp)
        return MagicMock(detect_async=detect_async)

    vision.HandLandmarker.create_from_options.side_effect = create
    for action in ('move', 'left_down', 'left_up', 'scroll', 'super_a'):
        def record(*args, action=action):
            events.append([frame['ms'], action, *args])
        getattr(controller, action).side_effect = record
    with redirect_stdout(None):
        result = app.main()
    assert result == 0 and frame is frames[-1]
    controller.close.assert_called_once_with()
    return events


class GestureBaseline(unittest.TestCase):
    def test_recorded_sessions(self):
        cases = Path(__file__).with_name('gestures.jsonl').read_text().splitlines()
        self.assertEqual(len(cases), 9)
        for line in cases:
            case = json.loads(line)
            with self.subTest(session=case['name']):
                self.assertEqual(session(case['frames'], case['screen']), case['events'])


if __name__ == '__main__':
    if sys.argv[1:] == ['replay']:
        data = json.load(sys.stdin)
        print(json.dumps(session(data['frames'], data['screen']), separators=(',', ':')))
    else:
        unittest.main()
