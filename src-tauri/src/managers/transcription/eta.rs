//! Remembers how long recent transcriptions took for each model and backend,
//! so the overlay can show how long a batch transcription will take.
//!
//! Whisper pads every chunk to 30 seconds, so a short clip costs about as much
//! as a full chunk. Timing is modelled as `ceil(x / 30) * E + x * D`: a fixed
//! cost `E` per 30s chunk plus `D` per second of audio, fitted to the last few
//! runs. For models without padded chunks `E` comes out small and the model
//! reduces to a plain per-second cost.
//!
//! Samples are kept under their own key in the settings store so they stay out
//! of `AppSettings`.

use crate::settings::SETTINGS_STORE_PATH;
use chrono::{Local, NaiveDate, TimeZone};
use log::warn;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tauri::AppHandle;
use tauri_plugin_store::StoreExt;

const STORE_KEY: &str = "transcription_eta";

/// Runs kept per model and backend.
const MAX_SAMPLES: usize = 5;

/// Clips shorter than this are dominated by noise rather than speed.
const MIN_SAMPLE_AUDIO_SECS: f64 = 1.0;

/// Seconds of audio Whisper decodes per chunk.
const CHUNK_SECS: f64 = 30.0;

/// Spread in clip length needed before both costs can be told apart.
const MIN_FIT_SPREAD_SECS: f64 = 20.0;

const MIN_CHUNK_COST_SECS: f64 = 0.05;
const MIN_PER_SEC_COST: f64 = 0.02;
const MAX_PER_SEC_COST: f64 = 1.0;
/// Without spread, the per-second cost is guessed as a small share of the
/// chunk cost, kept within this range.
const GUESS_PER_SEC_SHARE: f64 = 0.015;
const MAX_GUESSED_PER_SEC_COST: f64 = 0.15;

/// Estimates below this are left out so quick transcriptions don't flash a
/// countdown.
pub const MIN_ETA_MS: u64 = 2000;

/// One finished batch transcription.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub audio_secs: f64,
    pub transcribe_secs: f64,
    pub recorded_at_unix: i64,
}

impl Sample {
    fn is_valid(&self) -> bool {
        self.audio_secs.is_finite()
            && self.transcribe_secs.is_finite()
            && self.audio_secs >= MIN_SAMPLE_AUDIO_SECS
            && self.transcribe_secs > 0.0
    }

    fn local_date(&self) -> Option<NaiveDate> {
        Local
            .timestamp_opt(self.recorded_at_unix, 0)
            .single()
            .map(|time| time.date_naive())
    }
}

/// Recent samples per model and backend, oldest first.
pub type SpeedMap = HashMap<String, Vec<Sample>>;

/// The key samples are stored under: one per model and backend, since the same
/// model runs at very different speeds on a CPU and a GPU.
pub fn speed_key(model_id: &str, backend: &str) -> String {
    format!("{model_id}@{backend}")
}

/// Adds one measured transcription to `speeds`, keeping the newest
/// [`MAX_SAMPLES`]. Returns whether it was used; too-short clips and
/// implausible timings are ignored.
pub fn record_sample(speeds: &mut SpeedMap, key: &str, audio_secs: f64, elapsed_secs: f64) -> bool {
    record_sample_at(
        speeds,
        key,
        audio_secs,
        elapsed_secs,
        Local::now().timestamp(),
    )
}

fn record_sample_at(
    speeds: &mut SpeedMap,
    key: &str,
    audio_secs: f64,
    transcribe_secs: f64,
    recorded_at_unix: i64,
) -> bool {
    let sample = Sample {
        audio_secs,
        transcribe_secs,
        recorded_at_unix,
    };
    if !sample.is_valid() {
        return false;
    }
    let samples = speeds.entry(key.to_string()).or_default();
    samples.push(sample);
    let excess = samples.len().saturating_sub(MAX_SAMPLES);
    samples.drain(..excess);
    true
}

/// Expected transcription time for `audio_secs` of audio, or `None` when
/// there are no samples yet or the result would be too short to be worth
/// showing.
pub fn estimate_ms(speeds: &SpeedMap, key: &str, audio_secs: f64) -> Option<u64> {
    estimate_ms_on(speeds, key, audio_secs, Local::now().date_naive())
}

/// Like [`estimate_ms`], preferring samples from `today`: speed drifts with
/// load and power state, so today's runs say most about the next one. With
/// none yet today, the saved samples from earlier days are used.
fn estimate_ms_on(speeds: &SpeedMap, key: &str, audio_secs: f64, today: NaiveDate) -> Option<u64> {
    if !audio_secs.is_finite() || audio_secs <= 0.0 {
        return None;
    }
    let samples = speeds.get(key)?;
    let todays: Vec<Sample> = samples
        .iter()
        .filter(|sample| sample.local_date() == Some(today))
        .copied()
        .collect();
    let window = if todays.is_empty() {
        samples.as_slice()
    } else {
        todays.as_slice()
    };
    let (chunk_cost, per_sec_cost) = fit(window)?;
    let estimated = (chunks(audio_secs) * chunk_cost + audio_secs * per_sec_cost) * 1000.0;
    if !estimated.is_finite() || estimated < MIN_ETA_MS as f64 {
        return None;
    }
    Some(estimated.round() as u64)
}

fn chunks(audio_secs: f64) -> f64 {
    (audio_secs / CHUNK_SECS).ceil().max(1.0)
}

/// Fits the cost per chunk `E` and per second of audio `D` to `samples`.
fn fit(samples: &[Sample]) -> Option<(f64, f64)> {
    if samples.is_empty() {
        return None;
    }
    let per_sec_cost = match fit_per_sec_cost(samples) {
        Some(cost) => cost,
        None => guess_per_sec_cost(samples),
    };
    let chunk_cost = mean(samples, |s| {
        (s.transcribe_secs - per_sec_cost * s.audio_secs) / chunks(s.audio_secs)
    });
    Some((chunk_cost.max(MIN_CHUNK_COST_SECS), per_sec_cost))
}

/// Least-squares `D` for `t = c * E + x * D`, when the clips vary enough in
/// length to separate the two costs.
fn fit_per_sec_cost(samples: &[Sample]) -> Option<f64> {
    let first_chunks = chunks(samples.first()?.audio_secs);
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut distinct_chunks = false;
    let (mut cc, mut cx, mut xx, mut ct, mut xt) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for s in samples {
        let c = chunks(s.audio_secs);
        min_x = min_x.min(s.audio_secs);
        max_x = max_x.max(s.audio_secs);
        distinct_chunks |= c != first_chunks;
        cc += c * c;
        cx += c * s.audio_secs;
        xx += s.audio_secs * s.audio_secs;
        ct += c * s.transcribe_secs;
        xt += s.audio_secs * s.transcribe_secs;
    }
    if !distinct_chunks && max_x - min_x < MIN_FIT_SPREAD_SECS {
        return None;
    }
    let det = cc * xx - cx * cx;
    if det.abs() < f64::EPSILON * cc * xx {
        return None;
    }
    let per_sec_cost = (cc * xt - cx * ct) / det;
    if !per_sec_cost.is_finite() {
        return None;
    }
    Some(per_sec_cost.clamp(MIN_PER_SEC_COST, MAX_PER_SEC_COST))
}

/// Short clips alone can't separate the costs, so the per-second cost is
/// taken as a small share of the per-chunk time.
fn guess_per_sec_cost(samples: &[Sample]) -> f64 {
    let per_chunk = mean(samples, |s| s.transcribe_secs / chunks(s.audio_secs));
    let guess = per_chunk * GUESS_PER_SEC_SHARE;
    guess.clamp(MIN_PER_SEC_COST, MAX_GUESSED_PER_SEC_COST)
}

fn mean(samples: &[Sample], value: impl Fn(&Sample) -> f64) -> f64 {
    samples.iter().map(value).sum::<f64>() / samples.len() as f64
}

pub fn load_speeds(app: &AppHandle) -> SpeedMap {
    let Ok(store) = app.store(crate::portable::store_path(SETTINGS_STORE_PATH)) else {
        return SpeedMap::new();
    };
    store
        .get(STORE_KEY)
        .map(|value| parse_speeds(&value))
        .unwrap_or_default()
}

/// Reads stored samples one at a time, so a bad entry (hand-edited, or from
/// an older format) loses only itself.
fn parse_speeds(value: &serde_json::Value) -> SpeedMap {
    let Some(entries) = value.as_object() else {
        return SpeedMap::new();
    };
    entries
        .iter()
        .filter_map(|(key, value)| {
            let mut samples: Vec<Sample> = value
                .as_array()?
                .iter()
                .filter_map(|sample| serde_json::from_value::<Sample>(sample.clone()).ok())
                .filter(Sample::is_valid)
                .collect();
            let excess = samples.len().saturating_sub(MAX_SAMPLES);
            samples.drain(..excess);
            (!samples.is_empty()).then(|| (key.clone(), samples))
        })
        .collect()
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
    const DAY: i64 = 86_400;

    fn today() -> NaiveDate {
        Local::now().date_naive()
    }

    fn now() -> i64 {
        Local::now().timestamp()
    }

    fn with_samples(samples: &[(f64, f64)], recorded_at_unix: i64) -> SpeedMap {
        let mut speeds = SpeedMap::new();
        for &(audio, secs) in samples {
            assert!(record_sample_at(
                &mut speeds,
                KEY,
                audio,
                secs,
                recorded_at_unix
            ));
        }
        speeds
    }

    fn estimate_secs(speeds: &SpeedMap, audio_secs: f64) -> f64 {
        let ms = estimate_ms_on(speeds, KEY, audio_secs, today());
        ms.unwrap_or(0) as f64 / 1000.0
    }

    #[test]
    fn one_short_clip_does_not_predict_a_crawl() {
        let speeds = with_samples(&[(2.2, 9.5)], now());
        let five_minutes = estimate_secs(&speeds, 300.0);
        assert!(
            (120.0..=160.0).contains(&five_minutes),
            "got {five_minutes}s"
        );
    }

    #[test]
    fn varied_clips_recover_both_costs() {
        let runs = [(10.0, 10.0), (28.0, 13.0), (42.0, 23.0), (58.0, 31.0)];
        let speeds = with_samples(&runs, now());
        let (chunk_cost, per_sec_cost) = fit(&speeds[KEY]).unwrap_or_default();
        assert!((chunk_cost - 5.53).abs() < 0.1, "E = {chunk_cost}");
        assert!((per_sec_cost - 0.317).abs() < 0.01, "D = {per_sec_cost}");
        let predicted = estimate_secs(&speeds, 42.0);
        assert!((predicted - 23.0).abs() < 2.0, "got {predicted}s");
    }

    #[test]
    fn todays_samples_take_priority() {
        let mut speeds = with_samples(&[(10.0, 50.0)], now() - 3 * DAY);
        assert!(record_sample_at(&mut speeds, KEY, 10.0, 5.0, now()));
        let predicted = estimate_secs(&speeds, 60.0);
        assert!(predicted < 15.0, "got {predicted}s");
    }

    #[test]
    fn older_samples_are_used_when_none_are_from_today() {
        let speeds = with_samples(&[(10.0, 5.0)], now() - 3 * DAY);
        assert!(estimate_secs(&speeds, 60.0) > 0.0);
    }

    #[test]
    fn only_the_newest_samples_are_kept() {
        let speeds = with_samples(
            &[
                (1.0, 1.0),
                (2.0, 1.0),
                (3.0, 1.0),
                (4.0, 1.0),
                (5.0, 1.0),
                (6.0, 1.0),
            ],
            now(),
        );
        let audio: Vec<f64> = speeds[KEY].iter().map(|s| s.audio_secs).collect();
        assert_eq!(audio, [2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn short_clips_and_bad_timings_are_ignored() {
        let mut speeds = SpeedMap::new();
        assert!(!record_sample_at(&mut speeds, KEY, 0.5, 0.1, now()));
        assert!(!record_sample_at(&mut speeds, KEY, 10.0, 0.0, now()));
        assert!(!record_sample_at(&mut speeds, KEY, 10.0, -1.0, now()));
        assert!(!record_sample_at(&mut speeds, KEY, f64::NAN, 1.0, now()));
        assert!(speeds.is_empty());
    }

    #[test]
    fn samples_are_kept_per_model_and_backend() {
        let mut speeds = SpeedMap::new();
        let cpu = speed_key("small", "cpu");
        let gpu = speed_key("small", "vulkan");
        record_sample_at(&mut speeds, &cpu, 10.0, 5.0, now());
        record_sample_at(&mut speeds, &gpu, 10.0, 1.0, now());
        assert_eq!(speeds[&cpu].len(), 1);
        assert_eq!(speeds[&gpu].len(), 1);
        assert_eq!(estimate_ms_on(&speeds, "large@cpu", 60.0, today()), None);
    }

    #[test]
    fn no_estimate_without_samples_or_for_quick_runs() {
        assert_eq!(estimate_ms_on(&SpeedMap::new(), KEY, 30.0, today()), None);
        let speeds = with_samples(&[(10.0, 1.0)], now());
        assert_eq!(estimate_ms_on(&speeds, KEY, 5.0, today()), None);
        assert_eq!(estimate_ms_on(&speeds, KEY, 0.0, today()), None);
    }

    #[test]
    fn stored_samples_skip_bad_and_legacy_entries() {
        let stored = serde_json::json!({
            "legacy@cpu": 4.0,
            "text@cpu": "fast",
            "mixed@cpu": [
                { "audio_secs": 10.0, "transcribe_secs": 5.0, "recorded_at_unix": 1 },
                { "audio_secs": 0.5, "transcribe_secs": 5.0, "recorded_at_unix": 1 },
                { "audio_secs": 10.0, "transcribe_secs": -1.0, "recorded_at_unix": 1 },
                { "audio_secs": "10", "transcribe_secs": 5.0, "recorded_at_unix": 1 },
                null,
            ],
        });
        let speeds = parse_speeds(&stored);
        assert_eq!(speeds.len(), 1);
        assert_eq!(speeds["mixed@cpu"].len(), 1);
        assert_eq!(speeds["mixed@cpu"][0].audio_secs, 10.0);
    }

    #[test]
    fn stored_samples_that_are_not_a_map_load_as_empty() {
        assert!(parse_speeds(&serde_json::json!([1.0, 2.0])).is_empty());
    }
}
