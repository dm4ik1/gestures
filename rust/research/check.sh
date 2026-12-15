#!/usr/bin/env bash
# Run from anywhere. No physical input, camera, display, or model weights required.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
options=(--locked --release -j 2)
case ${1:-} in
    --cpu) options+=(--no-default-features) ;;
    '') ;;
    *) echo 'Usage: rust/research/check.sh [--cpu]' >&2; exit 2 ;;
esac
binary() {
    python3 -c 'import json,sys
print(next(j["executable"] for j in map(json.loads,sys.stdin)
           if j.get("executable") and j["target"]["name"] == "hand-control"))'
}
cargo build "${options[@]}" --message-format=json-render-diagnostics >"$work/build"
cargo test "${options[@]}" --no-run --message-format=json-render-diagnostics >"$work/test"
app=$(binary <"$work/build")
test_bin=$(binary <"$work/test")
"$test_bin"
# Reject invalid settings before accessing the network, real desktop or camera.
for option in HAND_CAMERA HAND_WIDTH HAND_HEIGHT HAND_BACKEND; do
    if env -u WAYLAND_DISPLAY -u DISPLAY XDG_CACHE_HOME="$work/empty" "$option"=bad "$app" --preview 2>"$work/error"; then
        echo "Unexpected success: $option" >&2
        exit 1
    fi
    grep -q "$option" "$work/error"
done
test ! -e "$work/empty"
python3 rust/research/test_gestures.py
python3 rust/research/test_sequences.py "$app"
python3 rust/research/test_portal.py "$test_bin"
python3 rust/research/test_hyprland.py "$test_bin"
env -u WAYLAND_DISPLAY QT_QPA_PLATFORM=xcb xvfb-run -a "$test_bin" --ignored --exact preview::view::tests::preview_window
