mod hypr;
mod portal;

use crate::gesture::{Action, Screen};
use anyhow::{Context, Result, anyhow, bail};
use std::{
    env,
    thread::{self, JoinHandle},
    time::Duration,
};
use tokio::{runtime::Builder, sync::mpsc, time::timeout};

const TIMEOUT: Duration = Duration::from_secs(2);

enum Backend {
    Hypr(hypr::Hyprland),
    Portal(Box<portal::Portal>),
}

impl Backend {
    async fn connect() -> Result<(Self, Screen)> {
        if env::var_os("WAYLAND_DISPLAY").is_none() {
            bail!("Потрібен сеанс Wayland. Для тесту є --preview");
        }
        if let Ok(signature) = env::var("HYPRLAND_INSTANCE_SIGNATURE")
            && !signature.is_empty()
        {
            let (hypr, screen) = hypr::Hyprland::connect(&signature).await?;
            Ok((Self::Hypr(hypr), screen))
        } else {
            let (portal, screen) = portal::Portal::connect().await.context(
                "Доступ до порталу RemoteDesktop не отримано. Для перегляду є --preview",
            )?;
            Ok((Self::Portal(Box::new(portal)), screen))
        }
    }

    async fn send(&self, action: Action) -> Result<()> {
        match self {
            Self::Hypr(h) => h.send(action).await,
            Self::Portal(p) => p.send(action).await,
        }
    }

    async fn release_keys(&self) {
        match self {
            Self::Hypr(h) => h.release_keys().await,
            Self::Portal(p) => p.release_keys().await,
        }
    }

    async fn run(self, mut rx: mpsc::Receiver<Action>) -> Result<()> {
        let mut down = false;
        let mut last = None;
        let mut queued = None;
        let mut result = Ok(());
        while let Some(mut action) = match queued.take() {
            Some(a) => Some(a),
            None => rx.recv().await,
        } {
            if rx.is_closed() {
                break;
            }
            // Coalesce adjacent moves but never move past a click or scroll.
            if matches!(action, Action::Move(..)) {
                while let Ok(next) = rx.try_recv() {
                    if !matches!(next, Action::Move(..)) {
                        queued = Some(next);
                        break;
                    }
                    action = next;
                }
            }
            if let Action::Move(x, y) = action {
                if last.is_some_and(|(px, py)| x.abs_diff(px) < 2 && y.abs_diff(py) < 2) {
                    continue;
                }
                last = Some((x, y));
            }
            if action == Action::LeftDown {
                down = true;
            }
            result = timeout(TIMEOUT, self.send(action))
                .await
                .context("Тайм-аут введення")
                .and_then(|r| r);
            if result.is_err() {
                if action == Action::SuperA {
                    let _ = timeout(TIMEOUT, self.release_keys()).await;
                }
                break;
            }
            if action == Action::LeftUp {
                down = false;
            }
        }
        // Includes window close, camera errors, Ctrl+C and an interrupted drag.
        if down {
            let released = timeout(TIMEOUT, self.send(Action::LeftUp))
                .await
                .context("Тайм-аут відпускання кнопки")
                .and_then(|r| r);
            result = result.and(released);
        }
        if let Self::Portal(p) = &self {
            let _ = timeout(TIMEOUT, p.close()).await;
        }
        result
    }
}

pub struct Input {
    pub screen: Screen,
    tx: Option<mpsc::Sender<Action>>,
    worker: Option<JoinHandle<Result<()>>>,
}

impl Input {
    pub fn open() -> Result<Self> {
        let runtime = Builder::new_current_thread().enable_all().build()?;
        let (backend, screen) = runtime.block_on(Backend::connect())?;
        let (tx, rx) = mpsc::channel(32);
        let worker = thread::Builder::new()
            .name("desktop-input".into())
            .spawn(move || runtime.block_on(backend.run(rx)))?;
        Ok(Self {
            screen,
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    pub fn send(&mut self, actions: impl IntoIterator<Item = Action>) -> Result<()> {
        if self.worker.as_ref().is_some_and(|w| w.is_finished()) {
            self.close()?;
            bail!("Введення зупинено");
        }
        for action in actions {
            let tx = self.tx.as_ref().context("Сеанс введення закритий")?;
            if let Err(err) = tx.try_send(action) {
                self.close()?;
                bail!("Черга введення недоступна: {err}");
            }
        }
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| anyhow!("Збій потоку введення"))??;
        }
        Ok(())
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        if let Err(err) = self.close() {
            eprintln!("Помилка закриття введення: {err:#}");
        }
    }
}
