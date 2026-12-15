//! Keep the two matched Burn packs together. Never feed a truncated or changed
//! network response into the model reader, including after a failed upgrade.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Read},
    path::{Path, PathBuf},
    time::Duration,
};

const BASE: &str = "https://codeberg.org/MyriadMinds/vtube-trackers/raw/commit/9ebc1358fe29ab9bc2a5092ea9f83d89385ef41f/weights";
const DETECTOR: Pack = Pack {
    file: "hand_detector.bpk",
    bytes: 4_560_392,
    digest: "7acc362b9e7b80d9ee86b461206970e3623a16834dd914fd8d9f5383b5580fcc",
};
const LANDMARKS: Pack = Pack {
    file: "hand_landmarks_detector.bpk",
    bytes: 10_877_440,
    digest: "f148859642116a9c0298f6b47db1a7b3128bcfc67de9512655675a33073a9b16",
};

struct Pack {
    file: &'static str,
    bytes: u64,
    digest: &'static str,
}

impl Pack {
    fn valid(&self, path: &Path) -> bool {
        if !fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == self.bytes) {
            return false;
        }
        let mut sha = Sha256::new();
        fs::File::open(path)
            .and_then(|mut f| io::copy(&mut f, &mut sha))
            .is_ok()
            && format!("{:x}", sha.finalize()) == self.digest
    }

    fn get(&self, dir: &Path) -> Result<PathBuf> {
        let path = dir.join(self.file);
        if self.valid(&path) {
            return Ok(path);
        }
        eprintln!("Завантажую {}…", self.file);
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(60)))
            .build();
        let agent: ureq::Agent = config.into();
        let mut response = agent
            .get(format!("{BASE}/{}", self.file))
            .call()
            .with_context(|| format!("Не вдалося завантажити {}", self.file))?;
        io::copy(
            &mut response.body_mut().as_reader().take(self.bytes + 1),
            &mut tmp,
        )?;
        ensure!(
            self.valid(tmp.path()),
            "Розмір або SHA-256 файлу {} не збігається",
            self.file
        );
        tmp.persist(&path)?;
        Ok(path)
    }
}

pub struct Models {
    pub detector: PathBuf,
    pub landmarks: PathBuf,
}

impl Models {
    pub fn load() -> Result<Self> {
        let cache = env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))
            .context("Не вказано HOME або XDG_CACHE_HOME")?
            .join("hand-control-rs");
        fs::create_dir_all(&cache)
            .with_context(|| format!("Кеш {} недоступний", cache.display()))?;
        Ok(Self {
            detector: DETECTOR.get(&cache)?,
            landmarks: LANDMARKS.get(&cache)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_modified_files_even_at_expected_size() {
        let pack = Pack {
            file: "test",
            bytes: 3,
            digest: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(pack.file);
        fs::write(&path, b"abc").unwrap();
        assert_eq!(pack.get(dir.path()).unwrap(), path);
        fs::write(&path, b"abd").unwrap();
        assert!(!pack.valid(&path));
        fs::write(&path, b"ab").unwrap();
        assert!(!pack.valid(&path));
    }
}
