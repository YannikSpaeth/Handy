//! Remembers how fast each model transcribes on each backend, so the overlay
//! can show how long a batch transcription will take.
//!
//! Speeds are kept as an exponential moving average of the real-time factor
//! (seconds of audio per second of work), under their own key in the settings
//! store so they stay out of `AppSettings`.

use crate::settings::SETTINGS_STORE_PATH;
use log::warn;
use std::collections::HashMap;
use tauri::AppHandle;
use tauri_plugin_store::StoreExt;

const STORE_KEY: &str = "transcription_rtf";

/// Weight of the newest sample in the moving average.
const EMA_ALPHA: f64 = 0.3;

/// Clips shorter than this are dominated by fixed overhead, not speed.
const MIN_SAMPLE_AUDIO_SECS: f64 = 1.0;

/// Real-time factors outside this range are treated as measurement noise.
const MIN_RTF: f64 = 0.05;
const MAX_RTF: f64 = 1000.0;

/// Estimates below this are left out so quick transcriptions don't flash a
/// countdown.
pub const MIN_ETA_MS: u64 = 2000;

pub type SpeedMap = HashMap<String, f64>;

/// The key a speed is stored under: one per model and backend, since the same
/// model runs at very different speeds on a CPU and a GPU.
pub fn speed_key(model_id: &str, backend: &str) -> String {
    format!("{model_id}@{backend}")
}

/// Folds one measured transcription into `speeds`. Returns whether it was
/// used; too-short clips and implausible timings are ignored.
pub fn record_sample(
    speeds: &mut SpeedMap,
    key: &str,
    audio_secs: f64,
    elapsed_secs: f64,
) -> bool {
    if !audio_secs.is_finite() || !elapsed_secs.is_finite() {
        return false;
    }
    if audio_secs < MIN_SAMPLE_AUDIO_SECS || elapsed_secs <= 0.0 {
        return false;
    }
    let sample = (audio_secs / elapsed_secs).clamp(MIN_RTF, MAX_RTF);
    let next = match speeds.get(key) {
        Some(&previous) if previous.is_finite() && previous > 0.0 => {
            EMA_ALPHA * sample + (1.0 - EMA_ALPHA) * previous
        }
        _ => sample,
    };
    speeds.insert(key.to_string(), next);
    true
}

/// Expected transcription time for `audio_secs` of audio, or `None` when
/// there is no speed yet or the result would be too short to be worth showing.
pub fn estimate_ms(speeds: &SpeedMap, key: &str, audio_secs: f64) -> Option<u64> {
    let rtf = *speeds.get(key)?;
    if !rtf.is_finite() || rtf <= 0.0 || !audio_secs.is_finite() || audio_secs <= 0.0 {
        return None;
    }
    let estimated = (audio_secs / rtf * 1000.0).round();
    if estimated < MIN_ETA_MS as f64 {
        return None;
    }
    Some(estimated as u64)
}

pub fn load_speeds(app: &AppHandle) -> SpeedMap {
    let Ok(store) = app.store(crate::portable::store_path(SETTINGS_STORE_PATH)) else {
        return SpeedMap::new();
    };
    store
        .get(STORE_KEY)
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

pub fn save_speeds(app: &AppHandle, speeds: &SpeedMap) {
    let store = match app.store(crate::portable::store_path(SETTINGS_STORE_PATH)) {
        Ok(store) => store,
        Err(error) => {
            warn!("Failed to open store for transcription speeds: {error}");
            return;
        }
    };
    match serde_json::to_value(speeds) {
        Ok(value) => store.set(STORE_KEY, value),
        Err(error) => warn!("Failed to serialize transcription speeds: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "model@cpu";

    #[test]
    fn first_sample_sets_the_speed() {
        let mut speeds = SpeedMap::new();
        assert!(record_sample(&mut speeds, KEY, 10.0, 2.0));
        assert_eq!(speeds[KEY], 5.0);
    }

    #[test]
    fn later_samples_blend_into_a_moving_average() {
        let mut speeds = SpeedMap::new();
        record_sample(&mut speeds, KEY, 10.0, 2.0);
        record_sample(&mut speeds, KEY, 10.0, 1.0);
        assert!((speeds[KEY] - (0.3 * 10.0 + 0.7 * 5.0)).abs() < 1e-9);
    }

    #[test]
    fn short_clips_and_bad_timings_are_ignored() {
        let mut speeds = SpeedMap::new();
        assert!(!record_sample(&mut speeds, KEY, 0.5, 0.1));
        assert!(!record_sample(&mut speeds, KEY, 10.0, 0.0));
        assert!(!record_sample(&mut speeds, KEY, 10.0, -1.0));
        assert!(!record_sample(&mut speeds, KEY, f64::NAN, 1.0));
        assert!(speeds.is_empty());
    }

    #[test]
    fn outliers_are_clamped() {
        let mut speeds = SpeedMap::new();
        record_sample(&mut speeds, KEY, 10.0, 1e-9);
        assert_eq!(speeds[KEY], MAX_RTF);
        let mut slow = SpeedMap::new();
        record_sample(&mut slow, KEY, 10.0, 1e6);
        assert_eq!(slow[KEY], MIN_RTF);
    }

    #[test]
    fn speeds_are_kept_per_model_and_backend() {
        let mut speeds = SpeedMap::new();
        let cpu = speed_key("small", "cpu");
        let gpu = speed_key("small", "vulkan");
        let other = speed_key("large", "cpu");
        record_sample(&mut speeds, &cpu, 10.0, 5.0);
        record_sample(&mut speeds, &gpu, 10.0, 1.0);
        assert_eq!(speeds[&cpu], 2.0);
        assert_eq!(speeds[&gpu], 10.0);
        assert!(!speeds.contains_key(&other));
    }

    #[test]
    fn estimate_uses_the_stored_speed() {
        let mut speeds = SpeedMap::new();
        record_sample(&mut speeds, KEY, 10.0, 5.0);
        assert_eq!(estimate_ms(&speeds, KEY, 30.0), Some(15_000));
    }

    #[test]
    fn no_estimate_without_a_speed_or_for_quick_runs() {
        let mut speeds = SpeedMap::new();
        assert_eq!(estimate_ms(&speeds, KEY, 30.0), None);
        record_sample(&mut speeds, KEY, 10.0, 1.0);
        assert_eq!(estimate_ms(&speeds, KEY, 19.0), None);
        assert_eq!(estimate_ms(&speeds, KEY, 20.0), Some(2000));
        assert_eq!(estimate_ms(&speeds, KEY, 0.0), None);
    }
}
