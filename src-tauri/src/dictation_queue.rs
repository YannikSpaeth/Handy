//! Background transcription queue for dictations.
//!
//! Recording (capture) and transcription (decode) are decoupled: once a
//! recording stops and its WAV is safe on disk, the decode is queued on a
//! single worker thread and the shortcut is free to start the next recording.
//! Jobs drain strictly in order, so two decodes never compete for the CPU.
//!
//! A job whose result can no longer be pasted safely (another recording or
//! job overlapped it, or the focused window changed) is only saved to
//! history, announced with a completion sound and listed in
//! `unread_history.json` for external companions.

use log::{debug, error, warn};
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager};

/// Event carrying the number of dictations waiting for or in transcription.
pub const QUEUE_CHANGED_EVENT: &str = "transcription-queue-changed";

/// File (in the app data dir) listing finished dictations nobody has seen yet.
pub const UNREAD_HISTORY_FILE: &str = "unread_history.json";

/// Screenshots wider than this are box-downscaled by an integer factor.
#[cfg(target_os = "windows")]
const SCREENSHOT_MAX_WIDTH: usize = 1920;

pub type JobId = u64;

/// What a recording knew when it started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordingContext {
    /// File stem shared by the WAV and the screenshot, e.g. `handy-1796736877`.
    pub stem: String,
    /// Foreground window when recording started (Windows only).
    pub start_window: Option<isize>,
    /// Another job was transcribing or queued when this recording started.
    pub stacked: bool,
    /// A screenshot was captured and is being written next to the WAV.
    pub has_screenshot: bool,
}

impl RecordingContext {
    pub fn wav_file_name(&self) -> String {
        format!("{}.wav", self.stem)
    }

    pub fn screenshot_file_name(&self) -> Option<String> {
        self.has_screenshot
            .then(|| screenshot_file_name(&self.wav_file_name()))
    }
}

/// Pure FIFO bookkeeping: which jobs are in flight and which overlapped.
#[derive(Debug, Default)]
pub struct QueueState {
    next_job: JobId,
    pending: VecDeque<JobId>,
    stacked: HashSet<JobId>,
    last_stamp: i64,
    current: Option<(u64, RecordingContext)>,
}

impl QueueState {
    pub fn new() -> Self {
        Self::default()
    }

    /// A recording started. Every job still in flight now overlaps it, and the
    /// recording itself is stacked if any job was in flight.
    pub fn begin_recording(&mut self) -> bool {
        let stacked = !self.pending.is_empty();
        self.stacked.extend(self.pending.iter().copied());
        stacked
    }

    /// A unique, increasing timestamp for a recording's file stem, so two
    /// recordings inside one second never share a WAV name.
    pub fn next_stamp(&mut self, now: i64) -> i64 {
        let stamp = now.max(self.last_stamp.saturating_add(1));
        self.last_stamp = stamp;
        stamp
    }

    /// Queue a stopped recording. It is stacked if its recording was, or if
    /// another job is still ahead of it.
    pub fn enqueue(&mut self, recording_stacked: bool) -> JobId {
        let id = self.next_job;
        self.next_job = self.next_job.wrapping_add(1);
        if recording_stacked || !self.pending.is_empty() {
            self.stacked.insert(id);
        }
        self.pending.push_back(id);
        id
    }

    pub fn is_stacked(&self, id: JobId) -> bool {
        self.stacked.contains(&id)
    }

    pub fn finish(&mut self, id: JobId) {
        self.pending.retain(|&job| job != id);
        self.stacked.remove(&id);
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    #[cfg(test)]
    fn front(&self) -> Option<JobId> {
        self.pending.front().copied()
    }

    fn set_context(&mut self, session: u64, context: RecordingContext) {
        self.current = Some((session, context));
    }

    fn take_context(&mut self, session: u64) -> Option<RecordingContext> {
        match self.current.take() {
            Some((owner, context)) if owner == session => Some(context),
            other => {
                self.current = other;
                None
            }
        }
    }
}

static QUEUE: Lazy<Mutex<QueueState>> = Lazy::new(|| Mutex::new(QueueState::new()));

fn with_queue<T>(f: impl FnOnce(&mut QueueState) -> T) -> T {
    let mut guard = match QUEUE.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(&mut guard)
}

/// Whether to paste a finished job into the focused app. Never for a stacked
/// job, and only when the window focused at the start still has focus.
pub fn should_auto_paste(
    was_stacked: bool,
    start_window: Option<isize>,
    current_window: Option<isize>,
) -> bool {
    !was_stacked && start_window == current_window
}

/// The screenshot that belongs to a recording: same stem, `.png` extension.
pub fn screenshot_file_name(wav_file_name: &str) -> String {
    let stem = wav_file_name.strip_suffix(".wav").unwrap_or(wav_file_name);
    format!("{stem}.png")
}

/// Records the start of a recording for `session`: its file stem, focused
/// window, stacked state and (on Windows) a screenshot of the cursor's monitor.
pub fn begin_recording(
    session: u64,
    start_window: Option<isize>,
    screenshot: Option<Screenshot>,
    recordings_dir: Option<&Path>,
) {
    let screenshot = screenshot.zip(recordings_dir);
    let now = chrono::Utc::now().timestamp();
    let context = with_queue(|q| {
        let stacked = q.begin_recording();
        let stamp = q.next_stamp(now);
        let context = RecordingContext {
            stem: format!("handy-{stamp}"),
            start_window,
            stacked,
            has_screenshot: screenshot.is_some(),
        };
        q.set_context(session, context.clone());
        context
    });
    if context.stacked {
        debug!("Recording '{}' started while jobs are queued", context.stem);
    }
    if let Some((shot, dir)) = screenshot {
        let path = dir.join(screenshot_file_name(&context.wav_file_name()));
        let spawned = std::thread::Builder::new()
            .name("context-screenshot".into())
            .spawn(move || {
                if let Err(e) = shot.save_png(&path) {
                    debug!("Couldn't save context screenshot: {e}");
                }
            });
        if let Err(e) = spawned {
            debug!("Couldn't start the screenshot writer: {e}");
        }
    }
}

/// The context recorded at the start of `session`, or a fresh one.
pub fn take_context(session: u64) -> RecordingContext {
    let now = chrono::Utc::now().timestamp();
    with_queue(|q| {
        q.take_context(session).unwrap_or_else(|| RecordingContext {
            stem: format!("handy-{}", q.next_stamp(now)),
            start_window: None,
            stacked: !q.pending.is_empty(),
            has_screenshot: false,
        })
    })
}

pub fn enqueue(app: &AppHandle, recording_stacked: bool) -> JobId {
    let (id, count) = with_queue(|q| (q.enqueue(recording_stacked), q.pending_count()));
    emit_queue_changed(app, count);
    id
}

pub fn finish(app: &AppHandle, id: JobId) {
    let count = with_queue(|q| {
        q.finish(id);
        q.pending_count()
    });
    emit_queue_changed(app, count);
}

pub fn is_stacked(id: JobId) -> bool {
    with_queue(|q| q.is_stacked(id))
}

pub fn has_jobs() -> bool {
    with_queue(|q| q.pending_count() > 0)
}

fn emit_queue_changed(app: &AppHandle, count: usize) {
    if let Err(e) = app.emit(QUEUE_CHANGED_EVENT, count) {
        warn!("Failed to emit transcription queue count: {e}");
    }
}

type Job = Pin<Box<dyn Future<Output = ()> + Send>>;

/// The single worker: jobs run one at a time, in the order they were sent.
static WORKER: Lazy<Mutex<Option<Sender<Job>>>> = Lazy::new(|| Mutex::new(spawn_worker()));

fn spawn_worker() -> Option<Sender<Job>> {
    let (tx, rx) = mpsc::channel::<Job>();
    let spawned = std::thread::Builder::new()
        .name("transcription-queue".into())
        .spawn(move || {
            for job in rx {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    tauri::async_runtime::block_on(job)
                }));
                if let Err(e) = result {
                    error!("Transcription job panicked: {e:?}");
                }
            }
        });
    match spawned {
        Ok(_) => Some(tx),
        Err(e) => {
            error!("Failed to start the transcription queue worker: {e}");
            None
        }
    }
}

/// Run `job` on the queue worker after every job sent before it. Falls back
/// to the async runtime if the worker is unavailable.
pub fn submit(job: impl Future<Output = ()> + Send + 'static) {
    let job: Job = Box::pin(job);
    let job = {
        let guard = match WORKER.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        match guard.as_ref() {
            Some(tx) => match tx.send(job) {
                Ok(()) => return,
                Err(mpsc::SendError(job)) => job,
            },
            None => job,
        }
    };
    warn!("Transcription queue worker unavailable; running job directly");
    tauri::async_runtime::spawn(job);
}

/// The window that has keyboard focus, if the platform can tell.
#[cfg(target_os = "windows")]
pub fn foreground_window() -> Option<isize> {
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    // SAFETY: GetForegroundWindow takes no arguments and only reads state.
    let window = unsafe { GetForegroundWindow() };
    (!window.is_invalid()).then_some(window.0 as isize)
}

#[cfg(not(target_os = "windows"))]
pub fn foreground_window() -> Option<isize> {
    None
}

/// One entry in `unread_history.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnreadEntry {
    /// History entry id in `history.db`.
    pub id: i64,
    /// WAV file name in the recordings dir, e.g. `handy-1796736877.wav`.
    pub file_name: String,
    /// Matching screenshot in the recordings dir, if one was captured.
    pub screenshot_file: Option<String>,
    /// Unix seconds when the transcription finished.
    pub timestamp: i64,
}

pub fn unread_history_path(app: &AppHandle) -> Option<PathBuf> {
    crate::portable::resolve_app_data(app, UNREAD_HISTORY_FILE).ok()
}

/// Read the unread list; a missing or unreadable file is an empty list.
pub fn read_unread(path: &Path) -> Vec<UnreadEntry> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            warn!("Ignoring malformed {}: {e}", path.display());
            Vec::new()
        }),
        Err(_) => Vec::new(),
    }
}

/// Append `entry` (replacing any entry with the same id) and write the list
/// atomically: a temporary file in the same directory, then a rename.
pub fn append_unread(path: &Path, entry: UnreadEntry) -> std::io::Result<()> {
    let mut entries = read_unread(path);
    entries.retain(|e| e.id != entry.id);
    entries.push(entry);
    write_atomic(path, &serde_json::to_vec_pretty(&entries)?)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    {
        let mut file = fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    fs::rename(&tmp, path)
}

/// Mark a finished history entry unread for external companions.
pub fn mark_unread(app: &AppHandle, entry: UnreadEntry) {
    let Some(path) = unread_history_path(app) else {
        warn!("Couldn't resolve {UNREAD_HISTORY_FILE}");
        return;
    };
    if let Err(e) = append_unread(&path, entry) {
        warn!("Couldn't update {}: {e}", path.display());
    }
}

/// Where the recordings live, if history is available.
pub fn recordings_dir(app: &AppHandle) -> Option<PathBuf> {
    app.try_state::<Arc<crate::managers::history::HistoryManager>>()
        .map(|hm| hm.recordings_dir().to_path_buf())
}

/// Raw pixels of a captured monitor: top-down BGRA rows.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub struct Screenshot {
    width: usize,
    height: usize,
    bgra: Vec<u8>,
}

impl Screenshot {
    #[cfg(target_os = "windows")]
    fn save_png(&self, path: &Path) -> Result<(), String> {
        let factor = self.width.div_ceil(SCREENSHOT_MAX_WIDTH).max(1);
        let (rgb, width, height) =
            downscale_bgra_to_rgb(&self.bgra, self.width, self.height, factor);
        let width = u32::try_from(width).map_err(|e| e.to_string())?;
        let height = u32::try_from(height).map_err(|e| e.to_string())?;
        let file = fs::File::create(path).map_err(|e| e.to_string())?;
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(&rgb).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())
    }

    #[cfg(not(target_os = "windows"))]
    fn save_png(&self, _path: &Path) -> Result<(), String> {
        Err("screenshots are only supported on Windows".to_string())
    }
}

/// Convert top-down BGRA to RGB, averaging `factor`x`factor` blocks.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub fn downscale_bgra_to_rgb(
    bgra: &[u8],
    width: usize,
    height: usize,
    factor: usize,
) -> (Vec<u8>, usize, usize) {
    let factor = factor.max(1);
    let out_w = width / factor;
    let out_h = height / factor;
    let mut rgb = Vec::with_capacity(out_w * out_h * 3);
    let area = (factor * factor) as u32;
    for oy in 0..out_h {
        for ox in 0..out_w {
            let mut sum = [0u32; 3];
            for dy in 0..factor {
                let row = (oy * factor + dy) * width;
                for dx in 0..factor {
                    let i = (row + ox * factor + dx) * 4;
                    if let Some(px) = bgra.get(i..i + 3) {
                        sum[0] += u32::from(px[2]);
                        sum[1] += u32::from(px[1]);
                        sum[2] += u32::from(px[0]);
                    }
                }
            }
            rgb.extend(sum.iter().map(|s| (s / area) as u8));
        }
    }
    (rgb, out_w, out_h)
}

/// Capture the whole monitor under the mouse cursor. Best effort.
#[cfg(target_os = "windows")]
pub fn capture_cursor_monitor() -> Option<Screenshot> {
    match capture_cursor_monitor_inner() {
        Ok(shot) => Some(shot),
        Err(e) => {
            debug!("Context screenshot failed: {e}");
            None
        }
    }
}

#[cfg(not(target_os = "windows"))]
pub fn capture_cursor_monitor() -> Option<Screenshot> {
    None
}

#[cfg(target_os = "windows")]
fn capture_cursor_monitor_inner() -> Result<Screenshot, String> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC,
        GetMonitorInfoW, MonitorFromPoint, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER,
        BI_RGB, DIB_RGB_COLORS, HGDIOBJ, MONITORINFO, MONITOR_DEFAULTTONEAREST, SRCCOPY,
    };
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;

    // SAFETY: every handle is checked before use and released on every path;
    // the DIB pixels are copied out before the bitmap is deleted.
    unsafe {
        let mut cursor = POINT::default();
        GetCursorPos(&mut cursor).map_err(|e| e.to_string())?;
        let monitor = MonitorFromPoint(cursor, MONITOR_DEFAULTTONEAREST);
        let mut info = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !GetMonitorInfoW(monitor, &mut info).as_bool() {
            return Err("GetMonitorInfoW failed".to_string());
        }
        let rect = info.rcMonitor;
        let width = rect.right - rect.left;
        let height = rect.bottom - rect.top;
        if width <= 0 || height <= 0 {
            return Err(format!("empty monitor rect {width}x{height}"));
        }

        let screen = GetDC(None);
        if screen.is_invalid() {
            return Err("GetDC failed".to_string());
        }
        let memory = CreateCompatibleDC(Some(screen));
        if memory.is_invalid() {
            ReleaseDC(None, screen);
            return Err("CreateCompatibleDC failed".to_string());
        }

        let bitmap_info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                // Negative height: top-down rows.
                biHeight: -height,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let result = match CreateDIBSection(
            Some(memory),
            &bitmap_info,
            DIB_RGB_COLORS,
            &mut bits,
            None,
            0,
        ) {
            Ok(bitmap) if !bits.is_null() => {
                let previous = SelectObject(memory, HGDIOBJ::from(bitmap));
                let copied = BitBlt(
                    memory,
                    0,
                    0,
                    width,
                    height,
                    Some(screen),
                    rect.left,
                    rect.top,
                    SRCCOPY,
                );
                let shot = copied.map_err(|e| e.to_string()).map(|()| {
                    let (w, h) = (width as usize, height as usize);
                    let len = w * h * 4;
                    let bgra = std::slice::from_raw_parts(bits as *const u8, len).to_vec();
                    Screenshot {
                        width: w,
                        height: h,
                        bgra,
                    }
                });
                SelectObject(memory, previous);
                let _ = DeleteObject(HGDIOBJ::from(bitmap));
                shot
            }
            Ok(bitmap) => {
                let _ = DeleteObject(HGDIOBJ::from(bitmap));
                Err("CreateDIBSection returned no pixels".to_string())
            }
            Err(e) => Err(e.to_string()),
        };
        let _ = DeleteDC(memory);
        ReleaseDC(None, screen);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_drain_in_fifo_order() {
        let mut q = QueueState::new();
        let a = q.enqueue(false);
        let b = q.enqueue(false);
        let c = q.enqueue(false);
        assert_eq!(q.front(), Some(a));
        q.finish(a);
        assert_eq!(q.front(), Some(b));
        q.finish(b);
        assert_eq!(q.front(), Some(c));
        q.finish(c);
        assert_eq!(q.front(), None);
        assert_eq!(q.pending_count(), 0);
    }

    #[test]
    fn a_lone_job_is_not_stacked() {
        let mut q = QueueState::new();
        assert!(!q.begin_recording());
        let a = q.enqueue(false);
        assert!(!q.is_stacked(a));
    }

    #[test]
    fn a_recording_started_during_a_job_stacks_both() {
        let mut q = QueueState::new();
        let a = q.enqueue(false);
        let recording_stacked = q.begin_recording();
        assert!(recording_stacked);
        assert!(q.is_stacked(a), "the running job was overlapped");
        let b = q.enqueue(recording_stacked);
        assert!(q.is_stacked(b));
    }

    #[test]
    fn a_job_queued_behind_another_is_stacked() {
        let mut q = QueueState::new();
        let a = q.enqueue(false);
        let b = q.enqueue(false);
        assert!(!q.is_stacked(a));
        assert!(q.is_stacked(b));
    }

    #[test]
    fn a_recording_after_the_queue_drains_is_not_stacked() {
        let mut q = QueueState::new();
        let a = q.enqueue(false);
        q.finish(a);
        assert!(!q.is_stacked(a));
        assert!(!q.begin_recording());
        let b = q.enqueue(false);
        assert!(!q.is_stacked(b));
    }

    #[test]
    fn stamps_are_unique_and_increasing() {
        let mut q = QueueState::new();
        assert_eq!(q.next_stamp(100), 100);
        assert_eq!(q.next_stamp(100), 101);
        assert_eq!(q.next_stamp(100), 102);
        assert_eq!(q.next_stamp(200), 200);
    }

    #[test]
    fn context_is_taken_only_by_its_session() {
        let mut q = QueueState::new();
        let context = RecordingContext {
            stem: "handy-1".to_string(),
            start_window: Some(7),
            stacked: false,
            has_screenshot: true,
        };
        q.set_context(3, context.clone());
        assert_eq!(q.take_context(2), None);
        assert_eq!(q.take_context(3), Some(context));
        assert_eq!(q.take_context(3), None);
    }

    #[test]
    fn auto_paste_needs_an_unstacked_job_and_the_same_window() {
        assert!(should_auto_paste(false, Some(10), Some(10)));
        assert!(!should_auto_paste(false, Some(10), Some(11)));
        assert!(!should_auto_paste(true, Some(10), Some(10)));
        assert!(!should_auto_paste(false, Some(10), None));
        assert!(!should_auto_paste(false, None, Some(10)));
        // Platforms that can't tell the focused window keep normal pasting.
        assert!(should_auto_paste(false, None, None));
        assert!(!should_auto_paste(true, None, None));
    }

    #[test]
    fn screenshot_name_matches_the_wav_stem() {
        assert_eq!(
            screenshot_file_name("handy-1796736877.wav"),
            "handy-1796736877.png"
        );
        let context = RecordingContext {
            stem: "handy-1796736877".to_string(),
            start_window: None,
            stacked: false,
            has_screenshot: true,
        };
        assert_eq!(context.wav_file_name(), "handy-1796736877.wav");
        assert_eq!(
            context.screenshot_file_name().as_deref(),
            Some("handy-1796736877.png")
        );
        let without = RecordingContext {
            has_screenshot: false,
            ..context
        };
        assert_eq!(without.screenshot_file_name(), None);
    }

    fn entry(id: i64) -> UnreadEntry {
        UnreadEntry {
            id,
            file_name: format!("handy-{id}.wav"),
            screenshot_file: Some(format!("handy-{id}.png")),
            timestamp: id,
        }
    }

    #[test]
    fn unread_list_starts_empty_and_appends_in_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(UNREAD_HISTORY_FILE);
        assert!(read_unread(&path).is_empty());
        append_unread(&path, entry(1)).expect("append 1");
        append_unread(&path, entry(2)).expect("append 2");
        assert_eq!(read_unread(&path), vec![entry(1), entry(2)]);
        assert!(
            !dir.path().join("unread_history.json.tmp").exists(),
            "the temporary file is renamed into place"
        );
    }

    #[test]
    fn unread_list_replaces_an_entry_with_the_same_id() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(UNREAD_HISTORY_FILE);
        append_unread(&path, entry(1)).expect("append");
        let mut updated = entry(1);
        updated.timestamp = 99;
        append_unread(&path, updated.clone()).expect("replace");
        assert_eq!(read_unread(&path), vec![updated]);
    }

    #[test]
    fn malformed_unread_list_is_replaced() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(UNREAD_HISTORY_FILE);
        fs::write(&path, b"not json").expect("write");
        assert!(read_unread(&path).is_empty());
        append_unread(&path, entry(5)).expect("append");
        assert_eq!(read_unread(&path), vec![entry(5)]);
    }

    #[test]
    fn unread_json_uses_the_documented_fields() {
        let json = serde_json::to_value(entry(4)).expect("serialize");
        assert_eq!(
            json,
            serde_json::json!({
                "id": 4,
                "file_name": "handy-4.wav",
                "screenshot_file": "handy-4.png",
                "timestamp": 4
            })
        );
    }

    #[test]
    fn downscale_converts_bgra_to_rgb_and_averages_blocks() {
        // 2x2 BGRA image: blue, green / red, white.
        let bgra = [
            255, 0, 0, 255, 0, 255, 0, 255, //
            0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let (rgb, w, h) = downscale_bgra_to_rgb(&bgra, 2, 2, 1);
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgb, vec![0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255]);

        let (rgb, w, h) = downscale_bgra_to_rgb(&bgra, 2, 2, 2);
        assert_eq!((w, h), (1, 1));
        assert_eq!(rgb, vec![127, 127, 127]);
    }
}
