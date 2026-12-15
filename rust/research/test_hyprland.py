"""Test Rust Hyprland input with a private socket and two mock executables."""
import os
from pathlib import Path
import socket
from subprocess import Popen
import sys
from tempfile import TemporaryDirectory


def tool(directory, name, body):
    script = directory / name
    script.write_text('#!/bin/sh\nset -eu\n' + body)
    script.chmod(0o700)


def exercise(directory, test_binary):
    tool(directory, 'hyprctl', '''
[ "$*" = '-j monitors' ]
echo '[{"focused":true,"x":-900,"y":8,"width":1920,"height":1080,"scale":1.2,"transform":1}]'
''')
    tool(directory, 'ydotool', '''
echo "$*" >> "$XDG_RUNTIME_DIR/actions"
if [ "$*" = 'key 125:1 30:1 30:0 125:0' ]; then
    : > "$XDG_RUNTIME_DIR/hotkey"
elif [ "$*" = 'click 0x40' ] && [ -f "$XDG_RUNTIME_DIR/hotkey" ]; then
    : > "$XDG_RUNTIME_DIR/received"
fi
''')
    temp = str(directory)
    env = dict(os.environ, PATH=temp, HAND_CONTROL_MOCK_HYPR=temp, XDG_RUNTIME_DIR=temp,
               WAYLAND_DISPLAY='test-display', HYPRLAND_INSTANCE_SIGNATURE='mock')
    address = directory / 'hypr/mock/.socket.sock'
    address.parent.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.bind(str(address))
        sock.settimeout(8)
        sock.listen()
        with Popen([str(test_binary), '--ignored', '--exact', 'input::hypr::isolated_hyprland'], env=env) as proc:
            try:
                connection, _ = sock.accept()
                with connection:
                    connection.settimeout(2)
                    cmd = connection.makefile('rb').read()
                    assert cmd == b'/dispatch hl.dsp.cursor.move({ x = -350, y = 830 })', cmd
                    connection.sendall(b'ok')
                assert proc.wait(timeout=12) == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
    actual = (directory / 'actions').read_text().splitlines()
    assert actual == ['--help', 'click 0x40', 'click 0x80', 'mousemove --wheel -- 0 -2',
                      'key 125:1 30:1 30:0 125:0', 'click 0x40', 'click 0x80'], actual
    print('Hyprland: verified IPC and ydotool events using private tools')


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        exercise(Path(folder), Path(sys.argv[1]).resolve())
