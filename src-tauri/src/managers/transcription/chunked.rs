//! Long-form chunked decoding, shared by a live recording and a batch clip:
//! both cut the same audio at the same pauses and decode it the same way.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use log::{info, warn};
use tauri::AppHandle;
use transcribe_cpp::Transcript;

use super::{clean_chunk_text, eta, join_chunks, RunSetup, TranscriptionManager};
use crate::audio_toolkit::chunking::{self, ChunkConfig, Chunker};
use crate::clipboard::{self, PasteOutcome};
use crate::dictation_queue::{self, WindowFocus};
use crate::engine_supervisor::{recording_cpu_threads, CancelMark, EngineError, LoadedInfo};
use crate::language_detection::Plan;
use crate::managers::audio::create_detector;
use crate::overlay::{self, ChunkProgressPayload};
use crate::settings::{get_settings, AppSettings, VadBackend};

/// State for live incremental pasting of VAD-paused chunks while recording.
pub struct LivePasteSession {
    pub app: AppHandle,
    pub start_window: WindowFocus,
    pub session_id: u64,
    pasted_chunks: usize,
    pasted_transcript_count: usize,
    last_pasted_text: String,
    focus_lost: bool,
    disabled: bool,
}

impl LivePasteSession {
    pub fn new(app: AppHandle, start_window: WindowFocus, session_id: u64) -> Self {
        Self {
            app,
            start_window,
            session_id,
            pasted_chunks: 0,
            pasted_transcript_count: 0,
            last_pasted_text: String::new(),
            focus_lost: false,
            disabled: false,
        }
    }
}

/// Summary returned by [`ChunkedDecode::finish`] describing what was already
/// pasted incrementally while recording.
pub(super) struct LivePasteSummary {
    pub pasted_chunks: usize,
    pub pasted_transcript_count: usize,
    pub last_pasted_text: String,
    pub focus_lost: bool,
}

/// How a chunked decode's runs are set up: known up front (a whole clip), or
/// once the first chunk's audio can pick the language (a live recording).
pub(super) enum ChunkSetup {
    Ready(Box<RunSetup>),
    Pending(Box<PendingSetup>),
}

/// What a chunked decode's setup is resolved from.
pub(super) struct PendingSetup {
    pub plan: Plan,
    pub info: LoadedInfo,
    pub settings: AppSettings,
}

impl ChunkSetup {
    /// The setup, resolving a pending one with `audio`.
    fn resolve(&mut self, tm: &TranscriptionManager, audio: &[f32]) -> &RunSetup {
        if let Self::Pending(pending) = self {
            let setup = tm.setup_for(&pending.info, &pending.settings, &pending.plan, audio);
            *self = Self::Ready(Box::new(setup));
        }
        match self {
            Self::Ready(setup) => setup,
            Self::Pending(_) => unreachable!("resolved above"),
        }
    }
}

/// Cuts audio at pauses as it arrives and decodes each chunk once its cut is
/// certain, so a recording has only its last chunk left when it stops.
pub(super) struct ChunkedDecode<'a> {
    tm: &'a TranscriptionManager,
    /// Every chunk's run stops with one cancel.
    mark: CancelMark,
    setup: ChunkSetup,
    info: LoadedInfo,
    model_id: String,
    chunker: Chunker,
    transcripts: Vec<Transcript>,
    /// Trailing words from the previous non-empty chunk, passed as prompt
    /// context to the next chunk when the model supports it.
    prev_context: Option<String>,
    /// Optional live incremental pasting state (live recording mode only).
    live_paste: Option<LivePasteSession>,
    /// Router cancel flag for live sessions, checked before pasting a chunk.
    cancelled: Option<Arc<AtomicBool>>,
    /// True for a live recording session; false for offline batch clips.
    is_live: bool,
    /// Total chunks queued for decoding so far (for live overlay progress).
    total_queued: usize,
    /// The first run that failed or was cancelled; nothing more is decoded
    /// after it.
    failure: Option<EngineError>,
}

impl<'a> ChunkedDecode<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        tm: &'a TranscriptionManager,
        mark: CancelMark,
        setup: ChunkSetup,
        info: LoadedInfo,
        model_id: &str,
        backend: VadBackend,
        is_live: bool,
        live_paste: Option<LivePasteSession>,
        cancelled: Option<Arc<AtomicBool>>,
    ) -> Self {
        // The VAD is only loaded if the audio turns out long enough to cut.
        let app_handle = tm.app_handle.clone();
        let config = if is_live && info.supports_long_form {
            ChunkConfig::whisper_live()
        } else {
            ChunkConfig::default()
        };
        if is_live {
            overlay::emit_chunk_progress(
                &tm.app_handle,
                ChunkProgressPayload {
                    total: 0,
                    done: 0,
                    active: None,
                    active_eta_ms: None,
                },
            );
        }
        Self {
            tm,
            mark,
            setup,
            info,
            model_id: model_id.to_string(),
            chunker: Chunker::with_config(
                Box::new(move || create_detector(backend, &app_handle)),
                config,
            ),
            transcripts: Vec::new(),
            prev_context: None,
            live_paste,
            cancelled,
            is_live,
            total_queued: 0,
            failure: None,
        }
    }

    /// A whole clip's chunks, decoded in order, and the setup they ran with.
    pub(super) fn decode_clip(
        tm: &'a TranscriptionManager,
        mark: CancelMark,
        setup: ChunkSetup,
        info: LoadedInfo,
        audio: Vec<f32>,
        model_id: &str,
        backend: VadBackend,
    ) -> Result<(Vec<Transcript>, RunSetup), EngineError> {
        let mut decode = Self::new(tm, mark, setup, info, model_id, backend, false, None, None);
        decode.push(audio);
        let (transcripts, setup, _) = decode.finish()?;
        Ok((transcripts, setup))
    }

    /// Samples pushed so far.
    pub(super) fn samples(&self) -> usize {
        self.chunker.samples()
    }

    /// Chunks decoded so far.
    pub(super) fn decoded(&self) -> usize {
        self.transcripts.len()
    }

    /// Whether a failure already ended the decode; [`finish`](Self::finish)
    /// reports it.
    pub(super) fn failed(&self) -> bool {
        self.failure.is_some()
    }

    /// Number of chunks already incrementally pasted during this recording.
    pub(super) fn pasted_chunks(&self) -> usize {
        self.live_paste.as_ref().map_or(0, |lp| lp.pasted_chunks)
    }

    /// Adds audio, decoding each chunk it makes certain.
    pub(super) fn push(&mut self, pcm: Vec<f32>) {
        if self.failure.is_some() {
            return;
        }
        let chunks = self.chunker.push(pcm);
        self.decode(chunks, false);
    }

    /// Decodes what is left. Every chunk's transcript in order, the setup
    /// they ran with, and any live-paste summary, or the run that failed or
    /// was cancelled.
    pub(super) fn finish(
        mut self,
    ) -> Result<(Vec<Transcript>, RunSetup, Option<LivePasteSummary>), EngineError> {
        if self.failure.is_none() {
            let chunks = self.chunker.finish();
            let tail_samples: usize = chunks.iter().map(Vec::len).sum();
            let tail_secs = tail_samples as f64 / 16_000.0;
            if self.is_live && tail_samples > 0 && overlay::is_session_showing() {
                let key = eta::speed_key(&self.model_id, &self.info.backend);
                let speeds = eta::load_speeds(&self.tm.app_handle);
                if let Some(estimated_ms) = eta::estimate_ms(&speeds, &key, tail_secs) {
                    overlay::emit_transcription_eta(&self.tm.app_handle, estimated_ms);
                }
            }
            let tail_started = Instant::now();
            self.decode(chunks, true);
            if self.is_live && self.failure.is_none() && tail_secs >= 1.0 {
                let elapsed_secs = tail_started.elapsed().as_secs_f64();
                if self.tm.current_backend().as_deref() == Some(self.info.backend.as_str()) {
                    let key = eta::speed_key(&self.model_id, &self.info.backend);
                    let mut speeds = eta::load_speeds(&self.tm.app_handle);
                    if eta::record_sample(&mut speeds, &key, tail_secs, elapsed_secs) {
                        eta::save_speeds(&self.tm.app_handle, &speeds);
                    }
                }
            }
        }
        if let Some(failure) = self.failure {
            return Err(failure);
        }
        if self.transcripts.len() > 1 {
            info!(
                "Decoded {:.1}s of audio in {} chunks",
                self.samples() as f64 / 16_000.0,
                self.transcripts.len()
            );
        }
        // No chunk at all (no audio) still needs a setup to finish with.
        self.setup.resolve(self.tm, &[]);
        let ChunkSetup::Ready(setup) = self.setup else {
            unreachable!("resolved above")
        };
        let summary = self.live_paste.map(|lp| LivePasteSummary {
            pasted_chunks: lp.pasted_chunks,
            pasted_transcript_count: lp.pasted_transcript_count,
            last_pasted_text: lp.last_pasted_text,
            focus_lost: lp.focus_lost,
        });
        Ok((self.transcripts, *setup, summary))
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Acquire))
            || self.tm.engine.is_cancelled(self.mark)
    }

    fn decode(&mut self, chunks: Vec<Vec<f32>>, is_final: bool) {
        if chunks.is_empty() {
            return;
        }
        if self.is_live {
            self.total_queued += chunks.len();
        }
        let supports_prompt = self.info.supports_context_prompt;
        for chunk in chunks {
            if self.failure.is_some() {
                return;
            }
            // The first chunk picks the language for every chunk.
            let mut run_options = self.setup.resolve(self.tm, &chunk).run_options.clone();
            if !self.transcripts.is_empty() && supports_prompt {
                run_options.prompt = self.prev_context.clone();
            }
            let n_threads = if !is_final
                && self.is_live
                && !self.info.on_gpu
                && self.tm.engine.is_recording_active()
            {
                recording_cpu_threads()
            } else {
                0
            };
            let audio_secs = chunk.len() as f64 / 16_000.0;
            if self.is_live {
                let idx = self.transcripts.len() + 1;
                let key = eta::speed_key(&self.model_id, &self.info.backend);
                let speeds = eta::load_speeds(&self.tm.app_handle);
                let active_eta_ms = eta::estimate_ms(&speeds, &key, audio_secs);
                overlay::emit_chunk_progress(
                    &self.tm.app_handle,
                    ChunkProgressPayload {
                        total: self.total_queued,
                        done: self.transcripts.len(),
                        active: Some(idx),
                        active_eta_ms,
                    },
                );
            }
            let started = Instant::now();
            match self.tm.run_batch_with_threads(
                self.mark,
                chunk,
                &run_options,
                &self.model_id,
                n_threads,
            ) {
                Ok(transcript) => {
                    if let Some(ctx) = chunking::trailing_prompt_context(&transcript.text) {
                        self.prev_context = Some(ctx);
                    }
                    self.transcripts.push(transcript);
                    if self.is_live && self.transcripts.len() == self.total_queued {
                        overlay::emit_chunk_progress(
                            &self.tm.app_handle,
                            ChunkProgressPayload {
                                total: self.total_queued,
                                done: self.transcripts.len(),
                                active: None,
                                active_eta_ms: None,
                            },
                        );
                    }
                    // Real-time factor: audio seconds decoded per second of
                    // wall clock. Floored so a near-instant decode reports a
                    // large factor instead of infinity.
                    let elapsed_secs = started.elapsed().as_secs_f64().max(1e-6);
                    info!(
                        "Decoded long-form chunk {} ({:.1}s of audio) in {:.2}s ({:.0}x real time)",
                        self.transcripts.len(),
                        audio_secs,
                        elapsed_secs,
                        audio_secs / elapsed_secs
                    );
                    if !is_final && self.live_paste.is_some() {
                        self.maybe_paste_live_chunk();
                    }
                }
                Err(e) => {
                    info!("Chunk decoding stopped: {}", e);
                    self.failure = Some(e);
                }
            }
        }
    }

    fn maybe_paste_live_chunk(&mut self) {
        if !self.tm.is_live_paste_enabled() || self.is_cancelled() {
            return;
        }
        let ChunkSetup::Ready(setup) = &self.setup else {
            return;
        };
        let (start_idx, start_window, session_id, pasted_chunks, last_pasted_text, app) = {
            let Some(lp) = self.live_paste.as_mut() else {
                return;
            };
            if lp.focus_lost || lp.disabled {
                return;
            }
            if lp.pasted_transcript_count >= self.transcripts.len() {
                return;
            }
            if !crate::actions::is_session_current(lp.session_id) {
                lp.disabled = true;
                return;
            }
            (
                lp.pasted_transcript_count,
                lp.start_window,
                lp.session_id,
                lp.pasted_chunks,
                lp.last_pasted_text.clone(),
                lp.app.clone(),
            )
        };

        let (raw_text, raw_lang) = join_chunks(self.transcripts[start_idx..].to_vec());
        let settings = get_settings(&self.tm.app_handle);
        let clean = clean_chunk_text(setup, raw_text, raw_lang, &settings);
        if clean.is_empty() {
            return;
        }

        let current_window = dictation_queue::foreground_window();
        if !dictation_queue::should_auto_paste(false, false, start_window, current_window) {
            info!(
                "Live paste paused: foreground window changed (start: {:?}, now: {:?})",
                start_window, current_window
            );
            if let Some(lp) = self.live_paste.as_mut() {
                lp.focus_lost = true;
            }
            return;
        }
        if !crate::actions::is_session_current(session_id)
            || self.is_cancelled()
            || !self.tm.is_live_paste_enabled()
        {
            return;
        }

        let to_paste = if pasted_chunks > 0 {
            let sep = chunking::join_separator(&last_pasted_text, &clean);
            format!("{sep}{clean}")
        } else {
            clean.clone()
        };
        let paste_result = clipboard::paste_chunk(to_paste, app);
        let Some(lp) = self.live_paste.as_mut() else {
            return;
        };
        match paste_result {
            Ok(PasteOutcome::Pasted) => {
                lp.pasted_chunks += 1;
                lp.pasted_transcript_count = self.transcripts.len();
                lp.last_pasted_text = clean;
            }
            Ok(PasteOutcome::Blocked) => {
                warn!("Live chunk paste blocked by elevated window; disabling live paste");
                lp.disabled = true;
            }
            Err(e) => {
                warn!("Live chunk paste failed ({e}); disabling live paste");
                lp.disabled = true;
            }
        }
    }
}
