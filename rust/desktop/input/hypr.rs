use crate::gesture::{Action, Screen};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{env, path::PathBuf, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
    process::Command,
    time::timeout,
};

#[derive(Deserialize)]
struct Monitor {
    focused: bool,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    scale: Option<f64>,
    transform: Option<i32>,
}

fn focused_screen(json: &[u8]) -> Result<Screen> {
    let monitors: Vec<Monitor> = serde_json::from_slice(json)?;
    let m = monitors
        .into_iter()
        .find(|m| m.focused)
        .context("Не знайдено активного монітора Hyprland")?;
    let scale = m.scale.filter(|s| *s > 0.0).unwrap_or(1.0);
    let mut width = (f64::from(m.width) / scale).round_ties_even() as i32;
    let mut height = (f64::from(m.height) / scale).round_ties_even() as i32;
    if m.transform.unwrap_or(0) % 2 != 0 {
        std::mem::swap(&mut width, &mut height);
    }
    let screen = Screen {
        x: m.x,
        y: m.y,
        width,
        height,
    };
    ensure!(screen.valid(), "Некоректний розмір монітора Hyprland");
    Ok(screen)
}

pub struct Hyprland {
    socket: PathBuf,
}

impl Hyprland {
    pub async fn connect(signature: &str) -> Result<(Self, Screen)> {
        let socket =
            PathBuf::from(env::var_os("XDG_RUNTIME_DIR").context("Немає XDG_RUNTIME_DIR")?)
                .join("hypr")
                .join(signature)
                .join(".socket.sock");
        let output = timeout(
            Duration::from_secs(3),
            Command::new("hyprctl")
                .args(["-j", "monitors"])
                .kill_on_drop(true)
                .output(),
        )
        .await
        .context("Тайм-аут hyprctl")??;
        ensure!(
            output.status.success(),
            "Не вдалося отримати список моніторів Hyprland"
        );
        let screen = focused_screen(&output.stdout)?;
        timeout(
            Duration::from_secs(2),
            Command::new("ydotool")
                .arg("--help")
                .kill_on_drop(true)
                .output(),
        )
        .await?
        .context("Не знайдено ydotool. Встанови пакунок ydotool")?;
        Ok((Self { socket }, screen))
    }

    async fn move_to(&self, x: i32, y: i32) -> Result<()> {
        let mut stream = UnixStream::connect(&self.socket)
            .await
            .context("Hyprland IPC")?;
        let command = format!("/dispatch hl.dsp.cursor.move({{ x = {x}, y = {y} }})");
        stream.write_all(command.as_bytes()).await?;
        stream.shutdown().await?;
        let mut buffer = [0u8; 256];
        let n = stream.read(&mut buffer).await?;
        let response = String::from_utf8_lossy(&buffer[..n]);
        let response = response.trim();
        ensure!(
            response.is_empty() || response.eq_ignore_ascii_case("ok"),
            "Hyprland: {response}"
        );
        Ok(())
    }

    async fn ydotool(args: &[&str]) -> Result<()> {
        let output = Command::new("ydotool")
            .args(args)
            .kill_on_drop(true)
            .output()
            .await?;
        ensure!(
            output.status.success(),
            "Перевір ydotoold і доступ до /dev/uinput: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        Ok(())
    }

    pub async fn send(&self, action: Action) -> Result<()> {
        match action {
            Action::Move(x, y) => timeout(Duration::from_millis(200), self.move_to(x, y)).await?,
            Action::LeftDown => Self::ydotool(&["click", "0x40"]).await,
            Action::LeftUp => Self::ydotool(&["click", "0x80"]).await,
            Action::Scroll(ticks) => {
                Self::ydotool(&["mousemove", "--wheel", "--", "0", &ticks.to_string()]).await
            }
            Action::SuperA => Self::ydotool(&["key", "125:1", "30:1", "30:0", "125:0"]).await,
        }
    }

    pub async fn release_keys(&self) {
        let _ = Self::ydotool(&["key", "30:0", "125:0"]).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotated_scaled_screen() {
        let m = focused_screen(br#"[{"focused":true,"x":-900,"y":8,"width":1920,"height":1080,"scale":1.2,"transform":1}]"#).unwrap();
        assert_eq!((m.x, m.y, m.width, m.height), (-900, 8, 900, 1600));
        assert!(focused_screen(b"[]").is_err());
    }
    #[test]
    fn dispatcher_over_local_test_socket() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let socket = dir.path().join("test.sock");
            let server = tokio::net::UnixListener::bind(&socket).unwrap();
            let task = tokio::spawn(async move {
                let (mut ipc, _) = server.accept().await.unwrap();
                let mut text = String::new();
                ipc.read_to_string(&mut text).await.unwrap();
                ipc.write_all(b"ok").await.unwrap();
                text
            });
            Hyprland { socket }
                .send(Action::Move(-10, 20))
                .await
                .unwrap();
            assert_eq!(
                task.await.unwrap(),
                "/dispatch hl.dsp.cursor.move({ x = -10, y = 20 })"
            );
        });
    }
}

#[cfg(test)]
#[test]
#[ignore = "run via rust/research/test_hyprland.py with private commands and socket"]
fn isolated_hyprland() -> Result<()> {
    use super::Input;
    let dir = PathBuf::from(env::var("HAND_CONTROL_MOCK_HYPR")?);
    ensure!(
        dir.is_absolute() && env::var_os("PATH").as_deref() == Some(dir.as_os_str()),
        "Missing private tools"
    );
    ensure!(
        env::var_os("XDG_RUNTIME_DIR").as_deref() == Some(dir.as_os_str())
            && env::var("HYPRLAND_INSTANCE_SIGNATURE")? == "mock",
        "Missing test socket"
    );
    let mut input = Input::open()?;
    assert_eq!(
        (
            input.screen.x,
            input.screen.y,
            input.screen.width,
            input.screen.height
        ),
        (-900, 8, 900, 1600)
    );
    input.send([
        Action::Move(-350, 830),
        Action::LeftDown,
        Action::LeftUp,
        Action::Scroll(-2),
        Action::SuperA,
        Action::LeftDown,
    ])?;
    let start = std::time::Instant::now();
    while !dir.join("received").is_file() && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(10));
    }
    input.close()?;
    ensure!(dir.join("received").is_file(), "Missing ydotool calls");
    Ok(())
}
