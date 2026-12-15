import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import "./RecordingOverlay.css";
import { commands, events } from "@/bindings";
import type {
  Notice,
  StreamPhase,
  StreamPhaseEvent,
  StreamTextEvent,
  StreamWorkKind,
} from "@/bindings";
import { NoticeBadgeIcon } from "@/components/icons/NoticeBadgeIcon";
import i18n, { syncLanguageFromSettings } from "@/i18n";
import { noticeDisplay } from "@/lib/notices";
import type { ModelStateEvent } from "@/lib/types/events";
import { getLanguageDirection } from "@/lib/utils/rtl";

type OverlayState =
  | "recording"
  | "streaming"
  | "transcribing"
  | "processing"
  | "notice"
  | "live_notice";

interface ChunkProgress {
  total: number;
  done: number;
  active: number | null;
  activeEtaMs: number | null;
}

const isNoticeState = (state: OverlayState) =>
  state === "notice" || state === "live_notice";

// Number of reactive bars in the waveform (the simple, smoothed style shared by
// every overlay form). Mic levels arrive as 16 FFT buckets; we take the first N.
const WAVE_BARS = 9;

// Only call out a model load in the Live preview once it has run this long.
// Warm loads finish in well under this (~0.2s on Apple Silicon, ~1.5s on a
// Windows CPU backend), so the common case never flashes a loading notice while
// the user is speaking; cold loads can take 40s+.
const SLOW_MODEL_LOAD_MS = 2000;

// Matches the delay in `hide_recording_overlay`, so a notice can fade out.
const OVERLAY_FADE_MS = 300;

// 13px padding on each side, the 16px badge and its 7px gap.
const NOTICE_PILL_CHROME = 49;

// How often the transcription countdown re-reads the clock.
const ETA_TICK_MS = 250;

// Remaining time as mm:ss, rounded up so it reads 00:00 only once it's due.
const fmtCountdown = (ms: number) => {
  const total = Math.ceil(Math.max(0, ms) / 1000);
  const minutes = String(Math.floor(total / 60)).padStart(2, "0");
  return `${minutes}:${String(total % 60).padStart(2, "0")}`;
};

// Compact countdown for the chunk chip (e.g. "12s" or "1m05s").
const fmtShortCountdown = (ms: number) => {
  const total = Math.ceil(Math.max(0, ms) / 1000);
  if (total < 60) return `${total}s`;
  const minutes = Math.floor(total / 60);
  return `${minutes}m${String(total % 60).padStart(2, "0")}s`;
};

const RecordingOverlay: React.FC = () => {
  const { t } = useTranslation();
  const [isVisible, setIsVisible] = useState(false);
  const [state, setState] = useState<OverlayState>("recording");
  // `Stream::play()` returning does not mean hardware callbacks are flowing.
  // Stay visually in an arming state until the backend processes the first
  // actual microphone sample chunk.
  const [captureReady, setCaptureReady] = useState(false);
  // Recording starts while the model loads in the background. Say so, otherwise
  // a cold start looks like an empty Live preview that ignores speech, then a
  // hung "Transcribing..." spinner. Once recording stops, any in-flight load is
  // the wait, so the working label reflects it immediately; the Live notice
  // waits for the load to be slow so fast loads don't flash it mid-speech.
  const [modelLoading, setModelLoading] = useState(false);
  const [modelLoadSlow, setModelLoadSlow] = useState(false);
  const modelLoadTimerRef = useRef<ReturnType<typeof setTimeout>>();
  // Latched per Live session: once the loading notice has opened the panel, keep
  // it open after the load so it doesn't collapse and reopen when text arrives.
  const [loadNoticeShown, setLoadNoticeShown] = useState(false);
  const [levels, setLevels] = useState<number[]>(Array(WAVE_BARS).fill(0));
  const [streamText, setStreamText] = useState<StreamTextEvent>({
    committed: "",
    tentative: "",
  });
  const [phase, setPhase] = useState<StreamPhase>("listening");
  const [workKind, setWorkKind] = useState<StreamWorkKind>("transcribing");
  const [elapsed, setElapsed] = useState(0);
  // Skip pasting the dictation being transcribed; reset for every overlay run.
  const [copyOnly, setCopyOnly] = useState(false);
  // Bumped on every show/hide so late copy-only replies can be recognised.
  const overlayRunRef = useRef(0);
  // Bumped on each new streaming session so the Live card remounts fresh (replays
  // the pop-in, and never animates in from the previous panel's open size).
  const [session, setSession] = useState(0);
  // Overlay placement (top vs bottom of the screen). The Live panel grows downward
  // from a top overlay (oldest line under the pill) and upward from a bottom one.
  const [position, setPosition] = useState<"top" | "bottom">("bottom");
  // True once live text overflows the cap. A top overlay fades its top edge only
  // while overflowing, so the resting first line stays crisp flush under the pill.
  const [overflowing, setOverflowing] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [noticeWidth, setNoticeWidth] = useState<number>();
  const noticeProbeRef = useRef<HTMLSpanElement>(null);
  const fadeTimerRef = useRef<ReturnType<typeof setTimeout>>();
  // Monotonic time the microphone became ready; null until then.
  const recordingStartedAtRef = useRef<number | null>(null);
  // Expected end of the current transcription on the `performance.now()`
  // clock, when the backend has a speed for this model; null hides the
  // countdown.
  const [etaDeadline, setEtaDeadline] = useState<number | null>(null);
  const [etaRemaining, setEtaRemaining] = useState(0);
  // Live chunking progress + per-chunk ETA shown in the separate chunk chip.
  const [chunkProgress, setChunkProgress] = useState<ChunkProgress | null>(
    null,
  );
  const [chunkEtaDeadline, setChunkEtaDeadline] = useState<number | null>(null);
  const [chunkEtaRemaining, setChunkEtaRemaining] = useState(0);
  const [livePasteEnabled, setLivePasteEnabled] = useState(true);

  const smoothedLevelsRef = useRef<number[]>(Array(16).fill(0));
  // Live-text scroll-back: the text region "sticks" to the newest line while the
  // user is at the bottom; if they scroll up to read history, auto-follow pauses
  // until they scroll back down.
  const capRef = useRef<HTMLDivElement>(null);
  const pinnedRef = useRef(true);
  const direction = getLanguageDirection(i18n.language);

  useEffect(() => {
    const setupEventListeners = async () => {
      const unlistenNotice = await listen<Notice>("overlay-notice", (event) => {
        clearTimeout(fadeTimerRef.current);
        setNotice(event.payload);
      });

      const unlistenShow = await listen("show-overlay", async (event) => {
        const overlayState = event.payload as OverlayState;
        clearTimeout(fadeTimerRef.current);
        // Any estimate belongs to the previous state; a new one follows this
        // event when the backend has one.
        setEtaDeadline(null);
        overlayRunRef.current += 1;
        if (!isNoticeState(overlayState)) setNotice(null);
        // Reset synchronously before settings I/O. A fast microphone can emit
        // recording-ready while the awaits below are in flight; resetting after
        // them would overwrite that event and leave the overlay stuck arming.
        if (overlayState !== "processing" && !isNoticeState(overlayState)) {
          setCopyOnly(false);
        }
        if (overlayState === "recording" || overlayState === "streaming") {
          setCaptureReady(false);
          setElapsed(0);
          recordingStartedAtRef.current = null;
          smoothedLevelsRef.current = Array(16).fill(0);
          setLevels(Array(WAVE_BARS).fill(0));
          setStreamText({ committed: "", tentative: "" });
          setChunkProgress(null);
          setChunkEtaDeadline(null);
          setChunkEtaRemaining(0);
          setLivePasteEnabled(true);
        } else if (isNoticeState(overlayState)) {
          setChunkProgress(null);
          setChunkEtaDeadline(null);
          setChunkEtaRemaining(0);
        }

        await syncLanguageFromSettings();
        // The Live panel flows downward from a top overlay and upward from a
        // bottom one; read the placement so the layout can flip to match.
        try {
          const settings = await commands.getAppSettings();
          if (settings.status === "ok") {
            setPosition(
              settings.data.overlay_position === "top" ? "top" : "bottom",
            );
          }
        } catch {
          // Keep the previous/default placement if settings can't be read.
        }
        setState(overlayState);
        if (overlayState === "streaming") {
          setPhase("listening");
          setWorkKind("transcribing");
          setElapsed(0);
          setLoadNoticeShown(false);
          setSession((s) => s + 1); // remount the card fresh for this session
        }
        setIsVisible(true);
      });

      const unlistenHide = await listen("hide-overlay", () => {
        setIsVisible(false);
        setCaptureReady(false);
        setEtaDeadline(null);
        setCopyOnly(false);
        setChunkProgress(null);
        setChunkEtaDeadline(null);
        setChunkEtaRemaining(0);
        setLivePasteEnabled(true);
        overlayRunRef.current += 1;
        // A notice keeps rendering while it fades. Dropping the transcript here
        // stops a later notice from showing an old session's text.
        clearTimeout(fadeTimerRef.current);
        fadeTimerRef.current = setTimeout(() => {
          setElapsed(0);
          recordingStartedAtRef.current = null;
          setNotice(null);
          setStreamText({ committed: "", tentative: "" });
        }, OVERLAY_FADE_MS);
      });

      const unlistenReady = await listen("recording-ready", () => {
        recordingStartedAtRef.current = performance.now();
        setElapsed(0);
        setCaptureReady(true);
      });

      const unlistenLevel = await listen<number[]>("mic-level", (event) => {
        const newLevels = event.payload as number[];
        // Exponential smoothing across the 16 buckets, then take the first N
        // bars for the shared waveform.
        const smoothed = smoothedLevelsRef.current.map((prev, i) => {
          const target = newLevels[i] || 0;
          return prev * 0.7 + target * 0.3;
        });
        smoothedLevelsRef.current = smoothed;
        setLevels(smoothed.slice(0, WAVE_BARS));
      });

      const unlistenStream = await events.streamTextEvent.listen((event) => {
        setStreamText(event.payload);
      });

      const unlistenPhase = await events.streamPhaseEvent.listen((event) => {
        const payload: StreamPhaseEvent = event.payload;
        setPhase(payload.phase);
        if (payload.kind) setWorkKind(payload.kind);
      });

      // The backend ends every `loading_started` with exactly one of completed
      // or failed, so only those end a load. Other events (e.g. `unloaded` from
      // the idle watcher) aren't ordered against an in-flight load and must not
      // clear it.
      const unlistenModel = await listen<ModelStateEvent>(
        "model-state-changed",
        (event) => {
          const type = event.payload.event_type;
          if (type === "loading_started") {
            clearTimeout(modelLoadTimerRef.current);
            setModelLoading(true);
            setModelLoadSlow(false);
            modelLoadTimerRef.current = setTimeout(
              () => setModelLoadSlow(true),
              SLOW_MODEL_LOAD_MS,
            );
          } else if (
            type === "loading_completed" ||
            type === "loading_failed"
          ) {
            clearTimeout(modelLoadTimerRef.current);
            setModelLoading(false);
            setModelLoadSlow(false);
          }
        },
      );

      const unlistenChunkProgress = await listen<ChunkProgress>(
        "chunk-progress",
        (event) => {
          const payload = event.payload;
          setChunkProgress(payload);
          if (payload.active !== null && payload.activeEtaMs !== null) {
            setChunkEtaDeadline(performance.now() + payload.activeEtaMs);
            setChunkEtaRemaining(payload.activeEtaMs);
          } else {
            setChunkEtaDeadline(null);
            setChunkEtaRemaining(0);
          }
        },
      );

      return () => {
        unlistenNotice();
        unlistenShow();
        unlistenHide();
        unlistenReady();
        unlistenLevel();
        unlistenStream();
        unlistenPhase();
        unlistenModel();
        unlistenChunkProgress();
        clearTimeout(modelLoadTimerRef.current);
        clearTimeout(fadeTimerRef.current);
      };
    };

    setupEventListeners();
  }, []);

  // Elapsed capture timer starts only once microphone samples are flowing.
  useEffect(() => {
    if (
      (state !== "recording" && state !== "streaming") ||
      !isVisible ||
      !captureReady
    ) {
      return;
    }
    // Derive from a monotonic start time so a busy webview can't make it drift.
    if (recordingStartedAtRef.current === null) {
      recordingStartedAtRef.current = performance.now();
    }
    const startMs = recordingStartedAtRef.current;
    const tick = () => {
      const sec = Math.floor((performance.now() - startMs) / 1000);
      setElapsed((prev) => (prev === sec ? prev : sec));
    };
    tick();
    const id = setInterval(tick, 250);
    return () => clearInterval(id);
  }, [state, isVisible, captureReady]);

  // Transcription estimate from the backend. Registration is async, so an
  // unmount before it resolves unlistens as soon as it does.
  useEffect(() => {
    let cancelled = false;
    let unlisten: UnlistenFn | undefined;
    listen<number>("transcription-eta", (event) => {
      // Read the clock here, not when React renders, so the countdown
      // starts when the backend did.
      setEtaDeadline(performance.now() + event.payload);
      setEtaRemaining(event.payload);
    }).then((fn) => {
      if (cancelled) fn();
      else unlisten = fn;
    });
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, []);

  // Transcription countdown. Each tick reads the clock rather than counting
  // ticks, so a throttled or late timer never drifts; it stops at 00:00.
  useEffect(() => {
    if (etaDeadline === null || state !== "transcribing" || !isVisible) return;
    const update = () => {
      const remaining = Math.max(0, etaDeadline - performance.now());
      setEtaRemaining(remaining);
      return remaining;
    };
    if (update() === 0) return;
    const id = setInterval(() => {
      if (update() === 0) clearInterval(id);
    }, ETA_TICK_MS);
    return () => clearInterval(id);
  }, [etaDeadline, state, isVisible]);

  // Per-chunk ETA countdown for the separate chunk progress chip.
  useEffect(() => {
    if (
      chunkEtaDeadline === null ||
      (state !== "recording" && state !== "transcribing") ||
      !isVisible
    ) {
      return;
    }
    const update = () => {
      const remaining = Math.max(0, chunkEtaDeadline - performance.now());
      setChunkEtaRemaining(remaining);
      return remaining;
    };
    if (update() === 0) return;
    const id = setInterval(() => {
      if (update() === 0) clearInterval(id);
    }, ETA_TICK_MS);
    return () => clearInterval(id);
  }, [chunkEtaDeadline, state, isVisible]);

  // Stick to the bottom as text streams in — but only while pinned, so a user who
  // has scrolled up to read history isn't yanked back down by the next chunk.
  useLayoutEffect(() => {
    const el = capRef.current;
    if (!el) return;
    // Fade the top edge only once text actually overflows the cap.
    setOverflowing(el.scrollHeight > el.clientHeight + 1);
    if (pinnedRef.current) el.scrollTop = el.scrollHeight;
  }, [streamText]);

  // `session` re-runs this when a new Live session starts mid-load (e.g. a
  // retry during a cold load), since the reset doesn't change the other deps.
  useEffect(() => {
    if (modelLoadSlow && state === "streaming") setLoadNoticeShown(true);
  }, [modelLoadSlow, state, session]);

  // Each fresh streaming session starts pinned to the bottom, fade cleared.
  useEffect(() => {
    pinnedRef.current = true;
    setOverflowing(false);
  }, [session]);

  const shownNotice = notice && isNoticeState(state) ? notice : null;
  const noticeTitle = shownNotice
    ? t(noticeDisplay(shownNotice.code).title)
    : "";

  // CSS can't animate to an intrinsic width, so a notice pill gets a measured one.
  useLayoutEffect(() => {
    const probe = noticeProbeRef.current;
    if (!probe) return;
    setNoticeWidth(
      Math.ceil(probe.getBoundingClientRect().width) + NOTICE_PILL_CHROME,
    );
  }, [noticeTitle, isVisible]);

  if (!isVisible && !shownNotice) return null;

  // Re-pin when the user is within ~a line of the bottom; unpin otherwise.
  const handleStreamScroll = () => {
    const el = capRef.current;
    if (!el) return;
    pinnedRef.current = el.scrollHeight - el.scrollTop - el.clientHeight <= 16;
  };

  const fmtTime = (s: number) =>
    `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

  const fmtRecordingTime = (s: number) => {
    const mins = String(Math.floor(s / 60)).padStart(2, "0");
    const secs = String(s % 60).padStart(2, "0");
    return `${mins}:${secs}`;
  };

  const transcribingLabel = modelLoading
    ? t("overlay.loadingModel")
    : t("overlay.transcribing");

  // ---- Shared building blocks (one visual language for every overlay form) ----
  const waveform = (
    <div className={`swave ${captureReady ? "ready" : "arming"}`}>
      {levels.map((v, i) => (
        <i
          key={i}
          style={{
            height: `${Math.max(3, Math.min(18, 3 + Math.pow(v, 0.7) * 15))}px`,
          }}
        />
      ))}
    </div>
  );

  const cancelBtn = (
    <button
      className="sx"
      data-tip={t("tray.cancel")}
      aria-label={t("tray.cancel")}
      onClick={() => commands.cancelOperation()}
    >
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <path
          d="M4 4 L12 12 M12 4 L4 12"
          stroke="currentColor"
          strokeWidth="1.6"
          strokeLinecap="round"
        />
      </svg>
    </button>
  );

  const toggleLivePaste = async () => {
    const next = !livePasteEnabled;
    const run = overlayRunRef.current;
    try {
      const applied = await commands.setLivePasteEnabled(next);
      if (run === overlayRunRef.current) setLivePasteEnabled(applied);
    } catch {
      // Keep the previous state if the backend can't be reached.
    }
  };

  const livePasteLabel = livePasteEnabled
    ? t("overlay.livePasteOn")
    : t("overlay.livePasteOff");

  const livePasteBtn = (
    <button
      className={`sx slive ${livePasteEnabled ? "active" : ""}`}
      data-tip={livePasteLabel}
      aria-label={livePasteLabel}
      aria-pressed={livePasteEnabled}
      onClick={toggleLivePaste}
    >
      {livePasteEnabled ? (
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path
            d="M9.2 1.8 L3.8 8.8 H7.8 L6.8 14.2 L12.2 7.2 H8.2 Z"
            fill="currentColor"
          />
        </svg>
      ) : (
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path
            d="M9.2 1.8 L3.8 8.8 H7.8 L6.8 14.2 L12.2 7.2 H8.2 Z"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.3"
            strokeLinejoin="round"
          />
          <path
            d="M2.5 2.5 L13.5 13.5"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
          />
        </svg>
      )}
    </button>
  );

  const toggleCopyOnly = async () => {
    const next = !copyOnly;
    const run = overlayRunRef.current;
    try {
      const applied = await commands.setActiveTranscriptionCopyOnly(next);
      // A reply that lands after the overlay moved on belongs to an old run.
      if (run === overlayRunRef.current) setCopyOnly(applied);
    } catch {
      // Keep the previous state if the backend can't be reached.
    }
  };

  const copyOnlyBtn = (
    <button
      className={`sx scopy ${copyOnly ? "active" : ""}`}
      data-tip={t("overlay.copyOnly")}
      aria-label={t("overlay.copyOnly")}
      aria-pressed={copyOnly}
      onClick={toggleCopyOnly}
    >
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <rect
          x="3"
          y="4"
          width="10"
          height="10"
          rx="1.5"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.5"
        />
        <path
          d="M6 4 V3 H10 V4"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
      </svg>
    </button>
  );

  // dot or timer (left) | waveform (center) | timer + live-paste + cancel (right) - same
  // structure for pill & panel, so the Live morph is a pure width change.
  const listeningRow = (
    showTimer: boolean,
    showCancel: boolean,
    showLeftTimer = false,
    showLivePaste = false,
  ) => (
    <div className="sbase">
      <div className="sbase-l">
        {showLeftTimer ? (
          <span className={`srec-timer ${captureReady ? "ready" : "arming"}`}>
            {fmtRecordingTime(elapsed)}
          </span>
        ) : (
          <span className={`sdot ${captureReady ? "ready" : "arming"}`} />
        )}
      </div>
      {waveform}
      <div className="sbase-r">
        {showTimer && <span className="stimer">{fmtTime(elapsed)}</span>}
        {showLivePaste && livePasteBtn}
        {showCancel && cancelBtn}
      </div>
    </div>
  );

  // spinner (left) | label (center) | cancel (right) - same 3-zone grid as the
  // listening row, so the label is centered. A countdown, when known, sits
  // beside the label. While transcribing, a copy-only toggle sits beside cancel.
  const workingRow = (
    label: string,
    showCancel: boolean,
    showCopyOnly = false,
    eta?: string,
  ) => (
    <div className="sbase">
      <div className="sbase-l">
        <span className="sspinner" />
      </div>
      {eta === undefined ? (
        <span className="swork-label">{label}</span>
      ) : (
        <span className="swork">
          <span className="swork-label">{label}</span>
          <span className="seta">{eta}</span>
        </span>
      )}
      <div className="sbase-r">
        {showCopyOnly && copyOnlyBtn}
        {showCancel && cancelBtn}
      </div>
    </div>
  );

  const noticeRow = (
    <div className="sbase snotice">
      <NoticeBadgeIcon className="nglyph" />
      <span className="nlabel">{noticeTitle}</span>
    </div>
  );
  const noticeProbe = shownNotice && (
    <span ref={noticeProbeRef} className="nlabel nprobe" aria-hidden="true">
      {noticeTitle}
    </span>
  );
  const noticeClass = shownNotice ? `cnotice level-${shownNotice.level}` : "";
  const dismissNotice = shownNotice
    ? () => commands.dismissOverlayNotice()
    : undefined;

  // ---- Live overlay: a pill that sculpts open into a panel ----
  const liveNotice = state === "live_notice" ? shownNotice : null;
  if (state === "streaming" || liveNotice) {
    const hasText =
      streamText.committed.length > 0 || streamText.tentative.length > 0;
    const working = !liveNotice && phase === "working";
    // A notice keeps the transcript; with none, the panel explains the notice.
    const noticeText =
      liveNotice && !hasText
        ? (noticeDisplay(liveNotice.code).explanation?.(t) ?? liveNotice.detail)
        : null;
    // While listening, a slow model load opens the panel with a notice where the
    // text would be, so speech that isn't transcribing yet doesn't look ignored.
    const loadingNotice = !liveNotice && modelLoadSlow && !working && !hasText;
    // Keep the panel open whenever there's text — even while finalizing — so the
    // transcript stays put under a working spinner instead of collapsing and
    // squishing the text mid-stream. Only fall back to the small working pill
    // when there was no text to preserve.
    const open = liveNotice
      ? hasText || !!noticeText
      : hasText || loadingNotice || (loadNoticeShown && !working);
    const collapsed = working && !hasText;

    return (
      <div dir={direction} className={`ov-stage ${position}`}>
        {noticeProbe}
        <div
          key={session}
          className={`scard ${open ? "open" : ""} ${collapsed ? "working" : ""} ${
            isVisible ? "" : "leaving"
          } ${noticeClass}`}
          style={liveNotice && !open ? { width: noticeWidth } : undefined}
          onClick={dismissNotice}
        >
          <div className="stext">
            <div className="stext-clip">
              <div
                className={`stext-cap ${overflowing ? "overflowing" : ""}`}
                ref={capRef}
                onScroll={handleStreamScroll}
              >
                <p>
                  {loadingNotice && (
                    <span className="sloading">
                      {t("overlay.loadingModel")}
                    </span>
                  )}
                  {noticeText && <span className="ndetail">{noticeText}</span>}
                  <span className="committed">
                    {streamText.committed ? streamText.committed + " " : ""}
                  </span>
                  <span className="tentative">{streamText.tentative}</span>
                  {/* Drop the blinking caret once finalizing — it's no longer
                      capturing, and a static spinner conveys the work. */}
                  {!working && !loadingNotice && !liveNotice && (
                    <span className="scaret" />
                  )}
                </p>
              </div>
            </div>
          </div>
          {liveNotice
            ? noticeRow
            : working
              ? workingRow(
                  workKind === "polishing"
                    ? t("overlay.processing")
                    : transcribingLabel,
                  true,
                  true,
                )
              : listeningRow(open, true)}
        </div>
      </div>
    );
  }

  // ---- Minimal overlay: exactly one row at a time — waveform (recording), or a
  // spinner + label (transcribing / processing). Never both. The pill animates its
  // width between them; the cancel button is in both rows so it stays put.
  const working = state === "transcribing" || state === "processing";
  const workLabel =
    state === "processing" ? t("overlay.processing") : transcribingLabel;
  const showChunkChip =
    chunkProgress !== null &&
    !shownNotice &&
    (state === "recording" || state === "transcribing");
  const eta =
    state === "transcribing" && !showChunkChip && etaDeadline !== null
      ? fmtCountdown(etaRemaining)
      : undefined;

  const renderChunkChip = () => {
    if (!showChunkChip || !chunkProgress) return null;
    if (state === "recording") {
      if (chunkProgress.total === 0) {
        return (
          <div className="chunk-chip idle">
            <span>{t("overlay.chunkListening")}</span>
          </div>
        );
      }
      if (chunkProgress.active !== null) {
        return (
          <div className="chunk-chip">
            <span className="chunk-spinner" />
            <span>
              {t("overlay.chunkActive", {
                active: chunkProgress.active,
                total: chunkProgress.total,
              })}
            </span>
            {chunkEtaDeadline !== null && (
              <span className="chunk-eta">
                {t("overlay.chunkEta", {
                  eta: fmtShortCountdown(chunkEtaRemaining),
                })}
              </span>
            )}
          </div>
        );
      }
      if (chunkProgress.done > 0) {
        return (
          <div className="chunk-chip done">
            <svg
              className="chunk-check"
              viewBox="0 0 16 16"
              aria-hidden="true"
            >
              <path
                d="M3.5 8.5 L6.5 11.5 L12.5 4.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span>
              {t("overlay.chunksDone", {
                done: chunkProgress.done,
                total: chunkProgress.total,
              })}
            </span>
          </div>
        );
      }
      return null;
    }

    // state === "transcribing"
    if (chunkProgress.active !== null) {
      const left = chunkProgress.total - chunkProgress.active;
      return (
        <div className="chunk-chip">
          <span>
            {t("overlay.chunkActive", {
              active: chunkProgress.active,
              total: chunkProgress.total,
            })}
          </span>
          {chunkEtaDeadline !== null && (
            <span className="chunk-eta">
              {t("overlay.chunkEta", {
                eta: fmtShortCountdown(chunkEtaRemaining),
              })}
            </span>
          )}
          {left > 0 && (
            <span className="chunk-left">
              {t("overlay.chunksLeft", { count: left })}
            </span>
          )}
        </div>
      );
    }

    return (
      <div className="chunk-chip idle">
        <span>{t("overlay.chunkFinalizing")}</span>
      </div>
    );
  };

  return (
    <div
      dir={direction}
      className={`ov-stage ${position} ov-fade ${isVisible ? "show" : ""}`}
    >
      {noticeProbe}
      <div className="ov-pill-row">
        <div
          className={`scard compact ${working && isVisible ? "cworking" : ""} ${noticeClass}`}
          style={shownNotice ? { width: noticeWidth } : undefined}
          onClick={dismissNotice}
        >
          {shownNotice
            ? noticeRow
            : working
              ? workingRow(workLabel, true, state === "transcribing", eta)
              : listeningRow(false, true, true, chunkProgress !== null)}
        </div>
        {renderChunkChip()}
      </div>
    </div>
  );
};

export default RecordingOverlay;
