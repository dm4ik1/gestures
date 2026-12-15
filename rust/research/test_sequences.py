"""Compare 20 deterministic synthetic sessions with a built Rust executable."""
import json
from random import Random
import subprocess
import sys

from test_gestures import session


def generate(random):
    screen = dict(x=random.choice([-1920, 0, 1920]), y=random.choice([0, -1080, 400]),
                  width=random.choice([1280, 1536, 1920]), height=random.choice([720, 864, 1080]))
    ms, frames = 0, []
    for _ in range(16):
        up = random.randrange(5)
        gap = random.choice([.01, .012, .05, .081, .125])
        for _ in range(random.randrange(4, 12)):
            f = dict(ms=ms, up=up, x=round(random.uniform(-.05, 1.05), 4),
                     y=round(random.uniform(-.05, 1.05), 4), gap=gap)
            if random.random() < .06:
                f = {'ms': ms, 'absent': True}
            elif random.random() < .11:
                f = {'ms': ms, 'skip': True}
            if not ms or random.random() < .023:
                f['key'] = ' '
            frames.append(f)
            ms += random.choice([47, 53, 61, 73, 113, 157, 213])
    return screen, frames


def compare(executable):
    random = Random(15385)
    events = total = 0
    for scenario in range(20):
        screen, frames = generate(random)
        expected = session(frames, screen)
        case = json.dumps(dict(screen=screen, frames=frames))
        actual = json.loads(subprocess.check_output([executable, 'replay'], input=case, text=True))
        if actual != expected:
            print('reproducer:', case, file=sys.stderr)
            raise AssertionError(f'{scenario}: Rust {actual!r}, Python {expected!r}')
        events += len(expected)
        total += len(frames)
    print(f'20 sessions, {total} frames, {events} actions, 0 mismatches')


if __name__ == '__main__':
    compare(sys.argv[1])
