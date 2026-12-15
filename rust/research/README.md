# Вихідна поведінка hand-control

Еталон: [`hand_control.py` у `a3f0b45`](https://github.com/dm4ik1/gestures/blob/a3f0b458bf85b4e27b6f8c0432576dcb5428c1e4/hand_control.py). Порівняння зі старим [`src/main.rs`](https://github.com/dm4ik1/gestures/blob/a3f0b458bf85b4e27b6f8c0432576dcb5428c1e4/src/main.rs):

| Параметр | Python | Старий Rust |
|---|---|---|
| Кадри | окремий трекер, подання до 24 разів/с, результат застаріває через 350 мс | трекер блокує прев’ю |
| Долоня / кулак | 650 / 650 мс | 600 / 550 мс |
| Відступ кадру / екрана, згладжування | 12% / 4%, 0,16 | 8% / 3,5%, 0,32 |
| Щипок: поріг натискання / відпускання | 0,030 / 0,068 після нормалізації обох осей | 0,050 / 0,075 відносно висоти |
| Щипок: підтвердження | 140 / 100 мс | 150 / 80 мс |
| Прокрутка | від 180 мс, відхилення 0,012 | від 220 мс, накопичення кроків по 0,030 |
| Super+A | 450 мс, повторне зведення після 250 мс | 550 мс, зведення одразу |
| Втрата руки | відпустити кнопку при першому порожньому результаті, не вимикати керування | після 180 мс відпустити, після 800 мс вимкнути керування |

## Повторна перевірка

З кореня репозиторію: `python3 rust/research/test_gestures.py`. Потрібна тільки стандартна бібліотека Python. `gestures.jsonl` містить 9 незалежних сеансів із синтетичними координатами, зокрема з від’ємною координатою монітора. Час, трекер, відео та пристрої введення імітовані. Список `events` отримано від самого `main()` перед чергою введення, **не** від реальної миші. Тому можливі повтори однакових координат. Перевірка не вимірює FPS і не перевіряє, наскільки добре модель бачить руку.

## Залежності й обмеження

- [opencv-rust](https://github.com/twistedfall/opencv-rust/blob/master/INSTALL.md) на Arch використовує системний OpenCV, а не пакунок `cv2` з Python. У репозиторії вже закріплено `opencv` 0.102.0.
- [`vtube-trackers` 1.0.1](https://docs.rs/crate/vtube-trackers/1.0.1/source/src/hand_landmarks.rs) повертає координати в пікселях: для порівняння з еталоном потрібно ділити `x` на ширину, `y` на висоту. Другий елемент кортежу — сторона руки, а не впевненість; вона міститься в `Detection.confidence`. Ваги `.bpk` для Burn не є прямою заміною файлу `.task` у MediaPipe Tasks. [Крейт `mediapipe` 0.1.0](https://docs.rs/mediapipe/0.1.0/mediapipe/) реалізує детекцію облич, не кистей рук.
- Обидві вихідні програми вимагають сеансу Hyprland. У KDE доступний [портал RemoteDesktop](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.RemoteDesktop.html) з явним дозволом користувача. Для абсолютних координат потрібен ідентифікатор обраного екрана з сеансу ScreenCast. Rust-інтерфейс: [ashpd](https://github.com/bilelmoussaoui/ashpd).

### Перевірка нативної програми

`./rust/research/check.sh` збирає release і запускає тести, включно з 20 додатковими сеансами фіксованого генератора. Для перевірки без підтримки GPU є `./rust/research/check.sh --cpu`. Потрібні `python`, `python-dbus`, `python-gobject`, `dbus`, `xorg-server-xvfb`, `xorg-xauth`. Не потрібні MediaPipe, Python OpenCV, моделі, вебкамера чи дозвіл на керування ПК. Тести із `#[ignore]` сценарій запускає окремо: вікно на Xvfb, KDE на приватній D-Bus та Hyprland із тестовим сокетом і тимчасовими `hyprctl`, `ydotool`.

Для порівняння на окремому зображенні (вже з моделями, але без камери) використай `./target/release/hand-control --check photo.jpg`. Приклад: [pointing_up.jpg](https://storage.googleapis.com/mediapipe-assets/pointing_up.jpg). Знайдені 21 орієнтир не гарантують ідентичних координат з MediaPipe Tasks.

### Область відстеження руки

Для першого кадру [vtube-trackers 1.0.1](https://docs.rs/crate/vtube-trackers/1.0.1/source/src/hand_detector.rs) вже зміщує та збільшує рамку. `tracker/region.rs` скасовує це перетворення, а далі відтворює налаштування MediaPipe 0.10.21: [рамка долоні](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/tasks/cc/vision/hand_detector/hand_detector_graph.cc#L126-L141), [вибір суглобів і поворот](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/modules/hand_landmark/calculators/hand_landmarks_to_rect_calculator.cc), [рамка наступного кадру](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarks_detector_graph.cc#L145-L151). Попри спільну геометрію, детектор, фільтрація прямокутників і семплювання пікселів можуть давати відмінні координати.

### Перевірка на фото

Порівняння на публічних [pointing_up.jpg](https://storage.googleapis.com/mediapipe-assets/pointing_up.jpg), [right_hands.jpg](https://storage.googleapis.com/mediapipe-assets/right_hands.jpg) і [thumb_up.jpg](https://storage.googleapis.com/mediapipe-assets/thumb_up.jpg) показало: на всіх трьох Rust знаходить руку, але для жесту з піднятим великим пальцем класифікація двох зігнутих пальців відрізняється від MediaPipe Tasks. Великий палець сам по собі не призначений на окрему команду. Ця перевірка не вимірює точність на відео. Перед дозволом на ввід перевір жести командою `./target/release/hand-control --preview`.
