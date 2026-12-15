# Керування ПК жестами — Arch Linux + Hyprland

Основна версія проєкту — Python у `hand_control.py`. Вона захоплює відео асинхронно через MediaPipe Tasks, показує окремо FPS прев’ю та MediaPipe, а рух миші надсилає в Hyprland через IPC. Кліки, прокрутка та клавіші надсилаються через `ydotool`/uinput. Для стабільної сумісності тут закріплені MediaPipe 0.10.21, Python 3.12 і OpenCV 4.10.

## Встановлення

У теці проєкту виконай:

```bash
sudo pacman -Syu
sudo pacman -S --needed uv ydotool xorg-xwayland
uv python install 3.12
uv venv --python 3.12 .venv-py312
uv pip install --python .venv-py312/bin/python -r requirements.txt
```

Запуск із вікном прев’ю на Wayland:

```bash
QT_QPA_PLATFORM=xcb .venv-py312/bin/python hand_control.py
```

Не запускай програму через `sudo`: їй потрібні сокети поточного сеансу Hyprland. Віртуальне середовище `.venv-py312` окреме від старого `.venv`, тому Python 3.14 і його пакунки не заважають.

Якщо `ydotool` має user service, увімкни його:

```bash
systemctl --user enable --now ydotool.service
```

Якщо буде помилка про daemon або `/dev/uinput`, перевір `systemctl --user status ydotool.service` та доступ до `/dev/uinput`.

Перший запуск завантажить модель MediaPipe у `~/.cache/hand_control/hand_landmarker.task`. Після цього трекінг працює локально.

## Жести

- Розкрита долоня 0,65 с — увімкнути керування.
- Кулак 0,65 с — пауза.
- Один піднятий палець — курсор.
- Щипок великим і вказівним — клік; утримуй щипок і рухай рукою, щоб перетягувати.
- Вказівний і середній — прокрутка; чутливість збільшена.
- Три пальці 0,45 с — Super+A.
- Пробіл — пауза/продовження, Q або Esc — вихід (коли вікно прев’ю у фокусі).

Камера працює в 320×240 для низької затримки. Вибрати іншу камеру чи роздільність можна змінними `HAND_CAMERA`, `HAND_WIDTH` і `HAND_HEIGHT`, наприклад:

```bash
HAND_CAMERA=1 HAND_WIDTH=640 HAND_HEIGHT=480 QT_QPA_PLATFORM=xcb .venv-py312/bin/python hand_control.py
```

Попередній Rust-варіант залишив у `src/main.rs`, але для запуску використовуй Python-команду вище.
