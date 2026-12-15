use crate::gesture::{Action, Screen};
use anyhow::{Context, Result, ensure};
use ashpd::desktop::{
    Session,
    remote_desktop::{Axis, DeviceType, KeyState, RemoteDesktop, SelectDevicesOptions},
    screencast::{Screencast, SelectSourcesOptions, SourceType},
};

// Linux input event codes as required by the RemoteDesktop portal.
const BTN_LEFT: i32 = 0x110;
const KEY_META: i32 = 125;
const KEY_A: i32 = 30;

pub struct Portal {
    remote: RemoteDesktop,
    session: Session<RemoteDesktop>,
    stream: u32,
}

impl Portal {
    pub async fn connect() -> Result<(Self, Screen)> {
        let remote = RemoteDesktop::new().await?;
        let cast = Screencast::new().await?;
        let session = remote.create_session(Default::default()).await?;
        let devices = DeviceType::POINTER | DeviceType::KEYBOARD;
        remote
            .select_devices(
                &session,
                SelectDevicesOptions::default().set_devices(devices),
            )
            .await?
            .response()?;
        // Absolute input requires the selected monitor's stream ID. No screen
        // frames are read: this program never opens the PipeWire remote.
        cast.select_sources(
            &session,
            SelectSourcesOptions::default()
                .set_multiple(false)
                .set_sources(SourceType::MONITOR),
        )
        .await?
        .response()?;
        eprintln!(
            "Вибери один екран у системному діалозі та дозволь керування мишею і клавіатурою."
        );
        let selection = remote
            .start(&session, None, Default::default())
            .await?
            .response()?;
        ensure!(
            selection.devices().contains(devices),
            "Немає дозволу на мишу або клавіатуру"
        );
        let stream = selection.streams().first().context("Не вибрано монітор")?;
        let (width, height) = stream.size().context("Портал не повернув розмір екрана")?;
        // Portal positions are stream-local logical pixels, not desktop coordinates.
        let screen = Screen {
            x: 0,
            y: 0,
            width,
            height,
        };
        ensure!(screen.valid(), "Портал повернув некоректний розмір екрана");
        Ok((
            Self {
                remote,
                session,
                stream: stream.pipe_wire_node_id(),
            },
            screen,
        ))
    }

    async fn key(&self, key: i32, state: KeyState) -> Result<()> {
        self.remote
            .notify_keyboard_keycode(&self.session, key, state, Default::default())
            .await?;
        Ok(())
    }

    pub async fn send(&self, action: Action) -> Result<()> {
        use KeyState::{Pressed, Released};
        match action {
            Action::Move(x, y) => {
                self.remote
                    .notify_pointer_motion_absolute(
                        &self.session,
                        self.stream,
                        x.into(),
                        y.into(),
                        Default::default(),
                    )
                    .await?
            }
            Action::LeftDown | Action::LeftUp => {
                let state = if action == Action::LeftDown {
                    Pressed
                } else {
                    Released
                };
                self.remote
                    .notify_pointer_button(&self.session, BTN_LEFT, state, Default::default())
                    .await?;
            }
            // Wayland positive axis = down; the original uses positive wheel = up.
            Action::Scroll(ticks) => {
                self.remote
                    .notify_pointer_axis_discrete(
                        &self.session,
                        Axis::Vertical,
                        -ticks,
                        Default::default(),
                    )
                    .await?
            }
            Action::SuperA => {
                self.key(KEY_META, Pressed).await?;
                self.key(KEY_A, Pressed).await?;
                self.key(KEY_A, Released).await?;
                self.key(KEY_META, Released).await?;
            }
        }
        Ok(())
    }

    pub async fn release_keys(&self) {
        let _ = self.key(KEY_A, KeyState::Released).await;
        let _ = self.key(KEY_META, KeyState::Released).await;
    }

    pub async fn close(&self) {
        let _ = self.session.close().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Backend;
    use tokio::sync::mpsc;

    #[test]
    #[ignore = "run via rust/research/test_portal.py on a private test bus"]
    fn isolated_portal() -> Result<()> {
        let address = std::env::var("HAND_CONTROL_MOCK_BUS")?;
        assert_eq!(std::env::var("DBUS_SESSION_BUS_ADDRESS")?, address);
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(async {
                // Refuse to emit any events unless this is our isolated mock service.
                let remote = RemoteDesktop::new().await?;
                assert_eq!(remote.version(), 7117);
                let (portal, screen) = Portal::connect().await?;
                assert_eq!(
                    (screen.x, screen.y, screen.width, screen.height),
                    (0, 0, 1280, 720)
                );
                let (tx, rx) = mpsc::channel(32);
                let worker = tokio::spawn(Backend::Portal(Box::new(portal)).run(rx));
                for event in [
                    Action::Move(10, 20),
                    Action::Move(300, 220),
                    Action::LeftDown,
                    Action::LeftUp,
                    Action::Scroll(2),
                    Action::SuperA,
                    Action::LeftDown,
                ] {
                    tx.try_send(event)?;
                }
                // Drain all queued events, then disconnect while dragging.
                drop(tx.reserve_many(32).await?);
                drop(tx);
                worker.await??;
                Ok(())
            })
    }
}
