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
use std::thread::JoinHandle;
use tauri::{AppHandle, Emitter, Manager};

/// Event carrying the number of dictations waiting for or in transcription.
pub const QUEUE_CHANGED_EVENT: &str = "transcription-queue-changed";

/// File (in the app data dir) listing finished dictations nobody has seen yet.
pub const UNREAD_HISTORY_FILE: &str = "unread_history.json";

/// Screenshots wider than this are box-downscaled by an integer factor.
#[cfg(target_os = "windows")]
const SCREENSHOT_MAX_WIDTH: usize = 1920;

pub type JobId = u64;

/// Which window had keyboard focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub enum WindowFocus {
    /// The platform can't tell (macOS, Linux): pasting follows the normal rules.
    Untracked,
    /// The platform tracks focus but the lookup failed: never paste blindly.
    Unknown,
    /// The focused window's handle.
    Window(isize),
}

impl WindowFocus {
    /// What a recording whose start was never recorded is treated as.
    pub fn unrecorded() -> Self {
        if cfg!(target_os = "windows") {
            WindowFocus::Unknown
        } else {
            WindowFocus::Untracked
        }
    }
}

/// A screenshot being written next to a recording on a background thread.
#[derive(Debug)]
pub struct ScreenshotHandle {
    path: PathBuf,
    writer: Option<JoinHandle<bool>>,
}

impl ScreenshotHandle {
    /// Run `write` on a background thread. A failed write leaves no file.
    pub fn spawn(
        path: PathBuf,
        write: impl FnOnce(&Path) -> Result<(), String> + Send + 'static,
    ) -> Option<Self> {
        let target = path.clone();
        let spawned = std::thread::Builder::new()
            .name("context-screenshot".into())
            .spawn(move || match write(&target) {
                Ok(()) => true,
                Err(e) => {
                    debug!("Couldn't save context screenshot: {e}");
                    let _ = fs::remove_file(&target);
                    false
                }
            });
        match spawned {
            Ok(writer) => Some(Self {
                path,
                writer: Some(writer),
            }),
            Err(e) => {
                debug!("Couldn't start the screenshot writer: {e}");
                None
            }
        }
    }

    /// Wait for the writer; whether the screenshot is on disk.
    fn wait(&mut self) -> bool {
        let written = match self.writer.take() {
            Some(writer) => writer.join().unwrap_or(false),
            None => true,
        };
        written && self.path.exists()
    }

    /// The screenshot's file name, once it is safely written.
    pub fn file_name(&mut self) -> Option<String> {
        if !self.wait() {
            return None;
        }
        self.path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
    }

    /// Wait for the writer, then delete whatever it wrote.
    pub fn discard(mut self) {
        self.wait();
        if self.path.exists() {
            if let Err(e) = fs::remove_file(&self.path) {
                warn!("Couldn't delete screenshot {}: {e}", self.path.display());
            }
        }
    }

    /// [`ScreenshotHandle::discard`] without blocking the caller.
    pub fn discard_in_background(self) {
        let spawned = std::thread::Builder::new()
            .name("discard-screenshot".into())
            .spawn(move || self.discard());
        if let Err(e) = spawned {
            warn!("Couldn't start screenshot cleanup: {e}");
        }
    }
}

/// What a recording knew when it started.
#[derive(Debug)]
pub struct RecordingContext {
    /// File stem shared by the WAV and the screenshot, e.g. `handy-1796736877`.
    pub stem: String,
    /// The window focused when recording started.
    pub start_window: WindowFocus,
    /// Another job was transcribing or queued when this recording started.
    pub stacked: bool,
    /// The screenshot taken when recording started, if any.
    pub screenshot: Option<ScreenshotHandle>,
}

impl RecordingContext {
    pub fn wav_file_name(&self) -> String {
        format!("{}.wav", self.stem)
    }

    /// The screenshot's file name if one was written for this recording.
    pub fn screenshot_file_name(&mut self) -> Option<String> {
        self.screenshot
            .as_mut()
            .and_then(ScreenshotHandle::file_name)
    }

    /// Drop this recording's screenshot from disk, without blocking.
    pub fn discard_screenshot(&mut self) {
        if let Some(screenshot) = self.screenshot.take() {
            screenshot.discard_in_background();
        }
    }
}

/// Pure FIFO bookkeeping: which jobs are in flight and which overlapped.
#[derive(Debug, Default)]
pub struct QueueState {
    next_job: JobId,
    pending: VecDeque<JobId>,
    stacked: HashSet<JobId>,
    copy_only: HashSet<JobId>,
    decided: HashSet<JobId>,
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

    /// A unique, increasing timestamp for a recording's file stem. Never
    /// reuses one from this run, nor one whose files already exist on disk
    /// (from an earlier run, or a clock that went backwards).
    pub fn next_stamp(&mut self, now: i64, taken: impl Fn(i64) -> bool) -> i64 {
        let mut stamp = now.max(self.last_stamp.saturating_add(1));
        while taken(stamp) {
            stamp = stamp.saturating_add(1);
        }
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
        self.copy_only.remove(&id);
        self.decided.remove(&id);
    }

    /// Mark the job now transcribing (the queue's head) as copy-only, or clear
    /// the mark. Returns the state in force afterwards: the requested one, or
    /// the unchanged one once the output decision is locked or when no job is
    /// active (false).
    pub fn set_active_copy_only(&mut self, enabled: bool) -> bool {
        let Some(&id) = self.pending.front() else {
            return false;
        };
        if self.decided.contains(&id) {
            return self.copy_only.contains(&id);
        }
        if enabled {
            self.copy_only.insert(id);
        } else {
            self.copy_only.remove(&id);
        }
        enabled
    }

    /// Commit `id`'s output decision: the copy-only state can no longer
    /// change. Returns whether the job is copy-only.
    pub fn lock_decision(&mut self, id: JobId) -> bool {
        self.decided.insert(id);
        self.copy_only.contains(&id)
    }

    #[cfg(test)]
    fn is_copy_only(&self, id: JobId) -> bool {
        self.copy_only.contains(&id)
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    #[cfg(test)]
    fn front(&self) -> Option<JobId> {
        self.pending.front().copied()
    }

    /// Remember the context of `session`; returns one it replaced, if any.
    fn set_context(&mut self, session: u64, context: RecordingContext) -> Option<RecordingContext> {
        self.current
            .replace((session, context))
            .map(|(_, context)| context)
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

    fn take_any_context(&mut self) -> Option<RecordingContext> {
        self.current.take().map(|(_, context)| context)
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

/// Whether to paste a finished job into the focused app. Never for a
/// copy-only or stacked job, and only when the window focused at the start
/// provably still has focus. Where focus is tracked, an unknown window is
/// never a match.
pub fn should_auto_paste(
    copy_only: bool,
    was_stacked: bool,
    start_window: WindowFocus,
    current_window: WindowFocus,
) -> bool {
    if copy_only || was_stacked {
        return false;
    }
    match (start_window, current_window) {
        (WindowFocus::Untracked, WindowFocus::Untracked) => true,
        (WindowFocus::Window(start), WindowFocus::Window(current)) => start == current,
        _ => false,
    }
}

/// The screenshot that belongs to a recording: same stem, `.png` extension.
pub fn screenshot_file_name(wav_file_name: &str) -> String {
    let stem = wav_file_name.strip_suffix(".wav").unwrap_or(wav_file_name);
    format!("{stem}.png")
}

/// Whether a recording stem's WAV or screenshot already exists in `dir`.
fn stem_taken(dir: Option<&Path>, stamp: i64) -> bool {
    dir.is_some_and(|dir| {
        let stem = format!("handy-{stamp}");
        dir.join(format!("{stem}.wav")).exists() || dir.join(format!("{stem}.png")).exists()
    })
}

/// Records the start of a recording for `session`: its file stem, focused
/// window, stacked state and (on Windows) a screenshot of the cursor's monitor.
pub fn begin_recording(
    session: u64,
    start_window: WindowFocus,
    screenshot: Option<Screenshot>,
    recordings_dir: Option<&Path>,
) {
    let now = chrono::Utc::now().timestamp();
    let (stem, stacked) = with_queue(|q| {
        let stacked = q.begin_recording();
        let stamp = q.next_stamp(now, |stamp| stem_taken(recordings_dir, stamp));
        (format!("handy-{stamp}"), stacked)
    });
    if stacked {
        debug!("Recording '{stem}' started while jobs are queued");
    }
    let screenshot = screenshot.zip(recordings_dir).and_then(|(shot, dir)| {
        let path = dir.join(format!("{stem}.png"));
        ScreenshotHandle::spawn(path, move |path| shot.save_png(path))
    });
    let context = RecordingContext {
        stem,
        start_window,
        stacked,
        screenshot,
    };
    // A context nobody took belongs to a recording that never stopped.
    if let Some(mut stale) = with_queue(|q| q.set_context(session, context)) {
        stale.discard_screenshot();
    }
}

/// The context recorded at the start of `session`, or a fresh one.
pub fn take_context(session: u64, recordings_dir: Option<&Path>) -> RecordingContext {
    let now = chrono::Utc::now().timestamp();
    with_queue(|q| match q.take_context(session) {
        Some(context) => context,
        None => {
            let stamp = q.next_stamp(now, |stamp| stem_taken(recordings_dir, stamp));
            RecordingContext {
                stem: format!("handy-{stamp}"),
                start_window: WindowFocus::unrecorded(),
                stacked: q.pending_count() > 0,
                screenshot: None,
            }
        }
    })
}

/// A recording was cancelled before it stopped: drop its screenshot.
pub fn discard_current_recording() {
    if let Some(mut context) = with_queue(QueueState::take_any_context) {
        context.discard_screenshot();
    }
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

/// Skip the auto-paste of the transcribing job. Returns the state in force:
/// false when none is active, unchanged once its output decision is locked.
pub fn set_active_copy_only(enabled: bool) -> bool {
    with_queue(|q| q.set_active_copy_only(enabled))
}

/// Commit the job's output decision; whether it is copy-only.
pub fn lock_decision(id: JobId) -> bool {
    with_queue(|q| q.lock_decision(id))
}

/// Whether any dictation is queued or transcribing.
pub fn has_pending_or_active() -> bool {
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

/// The window that has keyboard focus.
#[cfg(target_os = "windows")]
pub fn foreground_window() -> WindowFocus {
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    // SAFETY: GetForegroundWindow takes no arguments and only reads state.
    let window = unsafe { GetForegroundWindow() };
    if window.is_invalid() {
        WindowFocus::Unknown
    } else {
        WindowFocus::Window(window.0 as isize)
    }
}

#[cfg(not(target_os = "windows"))]
pub fn foreground_window() -> WindowFocus {
    WindowFocus::Untracked
}

/// One entry in `unread_history.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnreadEntry {
    /// History entry id in `history.db`.
    pub id: i64,
    /// WAV file name in the recordings dir, e.g. `handy-1796736877.wav`.
    pub file_name: String,
    /// Matching screenshot in the recordings dir, if one was written.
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
/// atomically: a uniquely named temporary file in the same directory, then
/// a rename over the list.
pub fn append_unread(path: &Path, entry: UnreadEntry) -> std::io::Result<()> {
    let mut entries = read_unread(path);
    entries.retain(|e| e.id != entry.id);
    entries.push(entry);
    write_atomic(path, &serde_json::to_vec_pretty(&entries)?)
}

/// `unread_history.<pid>.<nanos>.tmp` next to `path`, so concurrent writers
/// never share a temporary file.
fn temp_path_for(path: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    path.with_file_name(format!("{stem}.{}.{nanos}.tmp", std::process::id()))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let tmp = temp_path_for(path);
    let written = write_then_rename(&tmp, path, bytes);
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

fn write_then_rename(tmp: &Path, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = fs::File::create(tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(tmp, path)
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
    match gdi::capture_cursor_monitor() {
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
mod gdi {
    use super::Screenshot;
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GdiFlush, GetDC,
        GetMonitorInfoW, MonitorFromPoint, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER,
        BI_RGB, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ, MONITORINFO, MONITOR_DEFAULTTONEAREST,
        SRCCOPY,
    };
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;

    /// The screen DC, released on drop.
    struct ScreenDc(HDC);
    impl Drop for ScreenDc {
        fn drop(&mut self) {
            // SAFETY: the DC came from GetDC(None) and is released once.
            unsafe { ReleaseDC(None, self.0) };
        }
    }

    /// A memory DC, deleted on drop.
    struct MemoryDc(HDC);
    impl Drop for MemoryDc {
        fn drop(&mut self) {
            // SAFETY: the DC came from CreateCompatibleDC and is deleted once,
            // after every guard that selects into it has dropped.
            unsafe {
                let _ = DeleteDC(self.0);
            }
        }
    }

    /// A DIB section, deleted on drop.
    struct Bitmap(HBITMAP);
    impl Drop for Bitmap {
        fn drop(&mut self) {
            // SAFETY: the bitmap is deselected (Selection dropped first) and
            // deleted once.
            unsafe {
                let _ = DeleteObject(HGDIOBJ::from(self.0));
            }
        }
    }

    /// A bitmap selected into a DC; restores the previous object on drop,
    /// before the bitmap itself is deleted.
    struct Selection {
        dc: HDC,
        previous: HGDIOBJ,
    }
    impl Drop for Selection {
        fn drop(&mut self) {
            // SAFETY: `previous` is what SelectObject returned for this DC.
            unsafe {
                SelectObject(self.dc, self.previous);
            }
        }
    }

    pub(super) fn capture_cursor_monitor() -> Result<Screenshot, String> {
        // SAFETY: every handle is checked before use and owned by a guard.
        // Guards drop in reverse order: the selection is restored before the
        // bitmap is deleted, and both before the DCs go. The DIB pixels are
        // read only after GdiFlush, while the bitmap is still alive.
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
            let screen = ScreenDc(screen);
            let memory = CreateCompatibleDC(Some(screen.0));
            if memory.is_invalid() {
                return Err("CreateCompatibleDC failed".to_string());
            }
            let memory = MemoryDc(memory);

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
            let bitmap = CreateDIBSection(
                Some(memory.0),
                &bitmap_info,
                DIB_RGB_COLORS,
                &mut bits,
                None,
                0,
            )
            .map_err(|e| e.to_string())?;
            let bitmap = Bitmap(bitmap);
            if bits.is_null() {
                return Err("CreateDIBSection returned no pixels".to_string());
            }

            let previous = SelectObject(memory.0, HGDIOBJ::from(bitmap.0));
            if previous.is_invalid() {
                return Err("SelectObject failed".to_string());
            }
            let selection = Selection {
                dc: memory.0,
                previous,
            };

            BitBlt(
                memory.0,
                0,
                0,
                width,
                height,
                Some(screen.0),
                rect.left,
                rect.top,
                SRCCOPY,
            )
            .map_err(|e| e.to_string())?;
            // Make sure GDI finished drawing into the DIB before reading it.
            let _ = GdiFlush();

            let (w, h) = (width as usize, height as usize);
            let bgra = std::slice::from_raw_parts(bits as *const u8, w * h * 4).to_vec();
            drop(selection);
            drop(bitmap);
            drop(memory);
            drop(screen);
            Ok(Screenshot {
                width: w,
                height: h,
                bgra,
            })
        }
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
        let free = |_| false;
        assert_eq!(q.next_stamp(100, free), 100);
        assert_eq!(q.next_stamp(100, free), 101);
        assert_eq!(q.next_stamp(100, free), 102);
        assert_eq!(q.next_stamp(200, free), 200);
    }

    #[test]
    fn stamps_skip_files_already_on_disk() {
        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(dir.path().join("handy-100.wav"), b"").expect("wav");
        fs::write(dir.path().join("handy-101.png"), b"").expect("png");
        let mut q = QueueState::new();
        let stamp = q.next_stamp(100, |stamp| stem_taken(Some(dir.path()), stamp));
        assert_eq!(
            stamp, 102,
            "an earlier run's recording must not be overwritten"
        );
    }

    fn context(stem: &str) -> RecordingContext {
        RecordingContext {
            stem: stem.to_string(),
            start_window: WindowFocus::Window(7),
            stacked: false,
            screenshot: None,
        }
    }

    #[test]
    fn context_is_taken_only_by_its_session() {
        let mut q = QueueState::new();
        assert!(q.set_context(3, context("handy-1")).is_none());
        assert!(q.take_context(2).is_none());
        assert_eq!(
            q.take_context(3).map(|c| c.stem).as_deref(),
            Some("handy-1")
        );
        assert!(q.take_context(3).is_none());
    }

    #[test]
    fn a_new_recording_returns_the_stale_context() {
        let mut q = QueueState::new();
        q.set_context(1, context("handy-1"));
        let stale = q.set_context(2, context("handy-2"));
        assert_eq!(stale.map(|c| c.stem).as_deref(), Some("handy-1"));
    }

    #[test]
    fn auto_paste_needs_an_unstacked_job_and_the_same_window() {
        use WindowFocus::*;
        assert!(should_auto_paste(false, false, Window(10), Window(10)));
        assert!(!should_auto_paste(false, false, Window(10), Window(11)));
        assert!(!should_auto_paste(false, true, Window(10), Window(10)));
    }

    #[test]
    fn copy_only_never_pastes_even_when_the_window_matches() {
        use WindowFocus::*;
        assert!(!should_auto_paste(true, false, Window(10), Window(10)));
        assert!(!should_auto_paste(true, false, Untracked, Untracked));
    }

    #[test]
    fn copy_only_marks_the_active_job_and_clears() {
        let mut q = QueueState::new();
        let a = q.enqueue(false);
        let b = q.enqueue(false);
        assert!(q.set_active_copy_only(true));
        assert!(q.is_copy_only(a));
        assert!(!q.is_copy_only(b));
        assert!(!q.set_active_copy_only(false));
        assert!(!q.is_copy_only(a));
    }

    #[test]
    fn copy_only_without_an_active_job_is_refused() {
        let mut q = QueueState::new();
        assert!(!q.set_active_copy_only(true));
    }

    #[test]
    fn copy_only_cannot_change_once_the_decision_is_locked() {
        let mut q = QueueState::new();
        let a = q.enqueue(false);
        assert!(!q.lock_decision(a));
        assert!(!q.set_active_copy_only(true));
        assert!(!q.is_copy_only(a));

        let b = q.enqueue(false);
        q.finish(a);
        assert!(q.set_active_copy_only(true));
        assert!(q.lock_decision(b));
        assert!(
            q.set_active_copy_only(false),
            "the locked state is reported"
        );
        assert!(q.is_copy_only(b));
    }

    #[test]
    fn copy_only_ends_with_its_job() {
        let mut q = QueueState::new();
        let a = q.enqueue(false);
        q.set_active_copy_only(true);
        q.finish(a);
        let b = q.enqueue(false);
        assert!(!q.is_copy_only(a));
        assert!(!q.is_copy_only(b));
    }

    #[test]
    fn auto_paste_refuses_an_unknown_window() {
        use WindowFocus::*;
        assert!(!should_auto_paste(false, false, Unknown, Unknown));
        assert!(!should_auto_paste(false, false, Window(10), Unknown));
        assert!(!should_auto_paste(false, false, Unknown, Window(10)));
    }

    #[test]
    fn auto_paste_keeps_working_where_focus_is_untracked() {
        use WindowFocus::*;
        assert!(should_auto_paste(false, false, Untracked, Untracked));
        assert!(!should_auto_paste(false, true, Untracked, Untracked));
    }

    #[test]
    fn screenshot_name_matches_the_wav_stem() {
        assert_eq!(
            screenshot_file_name("handy-1796736877.wav"),
            "handy-1796736877.png"
        );
        assert_eq!(
            context("handy-1796736877").wav_file_name(),
            "handy-1796736877.wav"
        );
    }

    #[test]
    fn written_screenshot_reports_its_file_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("handy-5.png");
        let handle =
            ScreenshotHandle::spawn(path, |p| fs::write(p, b"png").map_err(|e| e.to_string()));
        let mut ctx = RecordingContext {
            screenshot: handle,
            ..context("handy-5")
        };
        assert_eq!(ctx.screenshot_file_name().as_deref(), Some("handy-5.png"));
    }

    #[test]
    fn failed_screenshot_has_no_file_name_and_no_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("handy-6.png");
        let handle = ScreenshotHandle::spawn(path.clone(), |p| {
            fs::write(p, b"partial").map_err(|e| e.to_string())?;
            Err("encoder failed".to_string())
        });
        let mut ctx = RecordingContext {
            screenshot: handle,
            ..context("handy-6")
        };
        assert_eq!(ctx.screenshot_file_name(), None);
        assert!(!path.exists());
    }

    #[test]
    fn discarding_a_cancelled_recording_removes_its_screenshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("handy-7.png");
        let handle = ScreenshotHandle::spawn(path.clone(), |p| {
            fs::write(p, b"png").map_err(|e| e.to_string())
        })
        .expect("spawn");
        handle.discard();
        assert!(
            !path.exists(),
            "a cancelled take leaves no screenshot behind"
        );
    }

    fn entry(id: i64) -> UnreadEntry {
        UnreadEntry {
            id,
            file_name: format!("handy-{id}.wav"),
            screenshot_file: Some(format!("handy-{id}.png")),
            timestamp: id,
        }
    }

    fn tmp_files(dir: &Path) -> usize {
        fs::read_dir(dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .count()
    }

    #[test]
    fn unread_list_starts_empty_and_appends_in_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(UNREAD_HISTORY_FILE);
        assert!(read_unread(&path).is_empty());
        append_unread(&path, entry(1)).expect("append 1");
        append_unread(&path, entry(2)).expect("append 2");
        assert_eq!(read_unread(&path), vec![entry(1), entry(2)]);
        assert_eq!(tmp_files(dir.path()), 0, "temporary files are renamed away");
    }

    #[test]
    fn unread_temp_file_is_unique_and_beside_the_list() {
        let path = Path::new("data").join(UNREAD_HISTORY_FILE);
        let tmp = temp_path_for(&path);
        assert_eq!(tmp.parent(), path.parent());
        let name = tmp
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let prefix = format!("unread_history.{}.", std::process::id());
        assert!(name.starts_with(&prefix), "{name}");
        assert!(name.ends_with(".tmp"), "{name}");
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
