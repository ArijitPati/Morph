"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  FileAudio,
  Loader2,
  Mic,
  Shield,
  ShieldCheck,
  Square,
  Upload,
  X,
} from "lucide-react";
import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";
import { PageContainer } from "@/components/layout/PageContainer";
import { RiskTimeline } from "@/components/detection/RiskTimeline";
import { useLiveDetection } from "@/hooks/useLiveDetection";
import { useTemporalDetection } from "@/hooks/useTemporalDetection";
import { upload, ApiError } from "@/services/api";
import type {
  DetectionResult,
  WindowedDetectionResult,
} from "@/types/detection";
import { toast } from "sonner";

// ─── Live pipeline identity ──────────────────────────────────────
// This page reuses the EXACT direct-microphone pipeline behind
// Live Call → Start Live Tracking: useLiveDetection (windowSec 4.0,
// aggregation mean, default model v2_robust) → WebSocket /ws/detect →
// FastAPI realtime.py → 132-feature extraction → XGBoost v2_robust →
// per-window P(FAKE) + aggregation → RiskTimeline (raw values) with the
// shared EWMA + hysteresis alert layer driving synthetic-voice alerts.
// No W2V2-AASIST on this path; no duplicate graph, audio, or scoring logic.

type LiveStatus = "idle" | "live" | "stopped" | "error";

const SUPPORTED_LABEL = "WAV · FLAC · WebM · OGG · MP3 (max 50 MB)";

function riskTone(risk: number | null): {
  text: string;
  chip: string;
  glow: string;
} {
  if (risk === null) {
    return {
      text: "text-muted-foreground",
      chip:
        "border-border bg-background/50 text-muted-foreground",
      glow: "shadow-none",
    };
  }
  if (risk >= 65) {
    return {
      text: "text-danger",
      chip: "border-danger/30 bg-danger/10 text-danger",
      glow: "shadow-[0_0_40px_-8px_rgba(239,68,68,0.35)]",
    };
  }
  if (risk >= 35) {
    return {
      text: "text-warning",
      chip: "border-warning/30 bg-warning/10 text-warning",
      glow: "shadow-[0_0_40px_-8px_rgba(245,158,11,0.3)]",
    };
  }
  return {
    text: "text-primary",
    chip: "border-primary/25 bg-primary/10 text-primary",
    glow: "shadow-[0_0_40px_-8px_rgba(6,214,160,0.35)]",
  };
}

// ─── Main Page ───────────────────────────────────────────────────

export default function DetectionPage() {
  // ── Live Detection (exact Live Call → Start Live Tracking logic) ──
  // No `model` passed: the hook defaults to v2_robust, identical to the
  // Live Call call-site. Graph shows raw per-window P(FAKE); the shared
  // EWMA + hysteresis detector below drives alerts only.
  const temporal = useTemporalDetection();
  const [liveAlertOpen, setLiveAlertOpen] = useState(false);
  const [liveAlertScore, setLiveAlertScore] = useState<number | null>(null);

  // Mirror of Live Call: aggregation HIGH with risk >= 65 raises an alert.
  const handleLiveAggregation = useCallback(
    (agg: { risk_level: string; risk_score: number }) => {
      if (agg.risk_level === "HIGH" && agg.risk_score >= 65) {
        setLiveAlertScore(agg.risk_score);
        setLiveAlertOpen(true);
      }
    },
    [],
  );

  // Mirror of Live Call temporal path: every completed window's RAW
  // fake probability feeds the shared EWMA + hysteresis state machine
  // (alpha 0.4; entry = 3 consecutive raw > 0.75 AND smoothed >= 0.82;
  // exit = smoothed <= 0.55). enteredFake fires once per REAL→FAKE flip.
  const handleLiveWindow = useCallback(
    (w: { fake_probability: number }) => {
      const decision = temporal.process(w.fake_probability);
      if (decision.enteredFake) {
        const risk = Math.round(w.fake_probability * 10000) / 100;
        setLiveAlertScore(risk);
        setLiveAlertOpen(true);
        toast.warning(`Potential synthetic voice detected — ${risk.toFixed(1)}% risk`, {
          description: "The Morph engine has flagged this voice stream.",
          duration: 8000,
        });
      }
    },
    [temporal],
  );

  const live = useLiveDetection({
    windowSec: 4.0,
    aggregation: "mean",
    onWindow: handleLiveWindow,
    onAggregation: handleLiveAggregation,
  });
  const [liveStarting, setLiveStarting] = useState(false);
  const liveErrorNotified = useRef<string | null>(null);

  const liveStatus: LiveStatus = live.error
    ? "error"
    : live.isStreaming
      ? "live"
      : live.windows.length > 0
        ? "stopped"
        : "idle";

  // Latest real backend score: aggregated risk when available,
  // otherwise the most recent window's P(FAKE). Never synthesized.
  const liveRisk: number | null = live.aggregation
    ? live.aggregation.risk_score
    : live.windows.length > 0
      ? Math.round(
          live.windows[live.windows.length - 1].fake_probability * 10000,
        ) / 100
      : null;
  const liveTone = riskTone(liveRisk);

  // Surface pipeline errors (mic denied / WS failed / backend down) once.
  useEffect(() => {
    if (live.error && liveErrorNotified.current !== live.error) {
      liveErrorNotified.current = live.error;
      setLiveStarting(false);
      const msg = live.error.toLowerCase().includes("microphone")
        ? "Microphone unavailable — grant permission and try again."
        : "Live backend unreachable — ensure the FastAPI server is running, then retry.";
      toast.error(msg);
    }
    if (!live.error) liveErrorNotified.current = null;
  }, [live.error]);

  // useLiveDetection already tears down mic + socket on unmount; this
  // effect only clears the transient "starting" flag once streaming lands.
  useEffect(() => {
    if (live.isStreaming) setLiveStarting(false);
  }, [live.isStreaming]);

  const handleStartLive = useCallback(async () => {
    if (!live.isSupported) {
      toast.error("Live detection is not supported in this browser.");
      return;
    }
    setLiveStarting(true);
    live.reset();
    temporal.reset();
    setLiveAlertOpen(false);
    setLiveAlertScore(null);
    try {
      // Failures surface via live.error (handled by the effect above);
      // success flips live.isStreaming (cleared by its effect below).
      await live.startStreaming();
    } catch {
      setLiveStarting(false);
      toast.error("Could not start live detection.");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live.isSupported, live.isStreaming]);

  const handleStopLive = useCallback(() => {
    live.stopStreaming();
    temporal.reset();
    setLiveStarting(false);
    setLiveAlertOpen(false);
    setLiveAlertScore(null);
    toast.info("Live detection stopped.");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ── Upload Recording (reused REST pipeline) ────────────────
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<DetectionResult | null>(null);
  const [uploadWindows, setUploadWindows] =
    useState<WindowedDetectionResult | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [selectedModel, setSelectedModel] = useState<"v2_robust" | "w2v2_aasist">(
    "v2_robust",
  );
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileSelect = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      setSelectedFile(file);
      setUploadResult(null);
      setUploadWindows(null);
      setUploadError(null);
    },
    [],
  );

  const handleClearUpload = useCallback(() => {
    setSelectedFile(null);
    setUploadResult(null);
    setUploadWindows(null);
    setUploadError(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }, []);

  const handleAnalyzeUpload = useCallback(async () => {
    if (!selectedFile || uploading) return;
    setUploading(true);
    setUploadResult(null);
    setUploadWindows(null);
    setUploadError(null);
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const res = await upload<DetectionResult>(
        `/api/detection/analyze?model=${selectedModel}`,
        formData,
      );
      setUploadResult(res);

      // Windowed timeline for the same recording (same model).
      try {
        const formDataW = new FormData();
        formDataW.append("file", selectedFile);
        const windowed = await upload<WindowedDetectionResult>(
          `/api/detection/analyze-windowed?window_sec=4&aggregation=mean&model=${selectedModel}`,
          formDataW,
        );
        setUploadWindows(windowed);
      } catch {
        // Windowed timeline is secondary; single-shot verdict stands.
      }
      toast.success(
        `Analysis complete — ${res.verdict} (${res.risk_score.toFixed(1)}% risk)`,
      );
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.status === 400 || err.status === 422
            ? "That file could not be analyzed — use a supported audio format."
            : `Backend error (${err.status}). Try again shortly.`
          : "Could not reach the detection backend — ensure it is running.";
      setUploadError(msg);
      toast.error(msg);
    } finally {
      setUploading(false);
    }
  }, [selectedFile, uploading, selectedModel]);

  const uploadRisk = uploadResult ? uploadResult.risk_score : null;
  const uploadTone = riskTone(uploadRisk);

  return (
    <>
      <Navbar />
      <PageContainer>
        <div className="mx-auto max-w-4xl space-y-8">
          {/* Page header */}
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4 }}
          >
            <h1 className="text-2xl font-bold tracking-tight">Detection</h1>
            <p className="mt-1 text-sm text-muted-foreground">
              Morph is actively analyzing voice authenticity in real time.
            </p>
          </motion.div>

          {/* ═══════════════════════════════════════════════════
              1. LIVE DETECTION
              ═══════════════════════════════════════════════════ */}
          <motion.section
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.05 }}
            aria-label="Live voice detection"
            className={`overflow-hidden rounded-2xl border border-border bg-card transition-shadow duration-500 ${liveTone.glow}`}
          >
            {/* Header */}
            <div className="border-b border-border/60 px-5 pt-5 pb-4 sm:px-7 sm:pt-6">
              <div className="flex flex-wrap items-center gap-2">
                <span className="relative flex h-2.5 w-2.5">
                  {liveStatus === "live" && (
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-primary opacity-60" />
                  )}
                  <span
                    className={`relative inline-flex h-2.5 w-2.5 rounded-full ${
                      liveStatus === "live"
                        ? "bg-primary"
                        : liveStatus === "error"
                          ? "bg-danger"
                          : liveStatus === "stopped"
                            ? "bg-warning"
                            : "bg-muted-foreground/40"
                    }`}
                  />
                </span>
                <h2 className="text-sm font-bold uppercase tracking-[0.18em]">
                  Live Voice Detection
                </h2>
                <span
                  className={`ml-auto inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                    liveStatus === "live"
                      ? "border-primary/30 bg-primary/10 text-primary"
                      : liveStatus === "error"
                        ? "border-danger/30 bg-danger/10 text-danger"
                        : liveStatus === "stopped"
                          ? "border-warning/30 bg-warning/10 text-warning"
                          : "border-border bg-background/50 text-muted-foreground"
                  }`}
                >
                  {liveStatus === "live"
                    ? "● Live"
                    : liveStatus === "error"
                      ? "Connection error"
                      : liveStatus === "stopped"
                        ? "Stopped"
                        : "Idle"}
                </span>
              </div>
              <p className="mt-1.5 text-sm text-muted-foreground">
                Real-time AI voice authenticity analysis
              </p>
            </div>

            <div className="space-y-5 px-5 py-5 sm:px-7 sm:py-6">
              {/* Live score strip — real backend values only */}
              <div className="grid gap-3 sm:grid-cols-3">
                <div className="rounded-xl bg-background/50 px-4 py-3">
                  <p className="text-[10px] uppercase tracking-wider text-muted-foreground">
                    Current risk
                  </p>
                  <p className={`mt-0.5 text-2xl font-bold ${liveTone.text}`}>
                    {liveRisk !== null ? `${liveRisk.toFixed(1)}%` : "—"}
                  </p>
                  <p className="text-[11px] text-muted-foreground/70">
                    {live.aggregation
                      ? `Aggregated · ${live.aggregation.risk_level}`
                      : live.windows.length > 0
                        ? "Latest window P(FAKE)"
                        : "Awaiting detection"}
                  </p>
                </div>
                <div className="rounded-xl bg-background/50 px-4 py-3">
                  <p className="text-[10px] uppercase tracking-wider text-muted-foreground">
                    Verdict
                  </p>
                  <p className="mt-0.5 flex items-center gap-1.5 text-lg font-semibold">
                    {live.aggregation ? (
                      live.aggregation.aggregated_label_str === "FAKE" ? (
                        <>
                          <AlertTriangle className="h-4 w-4 text-danger" />
                          <span className="text-danger">Synthetic</span>
                        </>
                      ) : (
                        <>
                          <ShieldCheck className="h-4 w-4 text-primary" />
                          <span className="text-primary">Authentic</span>
                        </>
                      )
                    ) : (
                      <span className="text-muted-foreground">—</span>
                    )}
                  </p>
                  <p className="text-[11px] text-muted-foreground/70">
                    {live.aggregation
                      ? `${live.aggregation.n_fake}/${live.aggregation.total_windows} windows fake`
                      : "No verdict yet"}
                  </p>
                </div>
                <div className="rounded-xl bg-background/50 px-4 py-3">
                  <p className="text-[10px] uppercase tracking-wider text-muted-foreground">
                    Engine
                  </p>
                  <p className="mt-0.5 text-lg font-semibold">
                    XGBoost V2 Robust
                  </p>
                  <p className="text-[11px] text-muted-foreground/70">
                    132 acoustic features · 4 s windows
                  </p>
                </div>
              </div>

              {/* Graph — the SAME RiskTimeline used by Live Call */}
              <div>
                {liveStatus === "idle" && (
                  <div className="mb-3 flex items-center gap-2 rounded-lg border border-dashed border-border bg-background/40 px-4 py-2.5">
                    <Activity className="h-4 w-4 shrink-0 text-muted-foreground/60" />
                    <p className="text-xs text-muted-foreground">
                      Detection has not started — the graph is idle and no
                      audio is being captured. Press{" "}
                      <span className="font-semibold text-foreground">
                        Start Live Detection
                      </span>{" "}
                      to begin real-time analysis.
                    </p>
                  </div>
                )}
                {liveStatus === "live" && live.windows.length === 0 && (
                  <div className="mb-3 flex items-center gap-2 rounded-lg border border-primary/20 bg-primary/5 px-4 py-2.5">
                    <Loader2 className="h-4 w-4 shrink-0 animate-spin text-primary" />
                    <p className="text-xs text-muted-foreground">
                      Listening… the first risk score appears once the initial
                      4&nbsp;s window reaches the model. Speak into your
                      microphone.
                    </p>
                  </div>
                )}
                {liveStatus === "error" && live.error && (
                  <div className="mb-3 flex items-center gap-2 rounded-lg border border-danger/30 bg-danger/10 px-4 py-2.5">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-danger" />
                    <p className="text-xs text-danger">
                      {live.error.toLowerCase().includes("microphone")
                        ? "Microphone permission was denied or no microphone is available."
                        : "Could not connect to the detection backend. Ensure FastAPI is running and retry."}
                    </p>
                  </div>
                )}
                {/* Synthetic-voice alert — same trigger semantics as the
                    Live Call alert modal (temporal REAL→FAKE flip or
                    aggregation HIGH ≥ 65%). Dismiss = continue monitoring. */}
                {liveAlertOpen && (
                  <div className="mb-3 flex items-start gap-3 rounded-xl border border-danger/30 bg-danger/10 px-4 py-3">
                    <div className="rounded-lg bg-danger/10 p-1.5">
                      <AlertTriangle className="h-4 w-4 text-danger" />
                    </div>
                    <div className="flex-1">
                      <p className="text-xs font-semibold">
                        Potential Synthetic Voice Detected
                        {liveAlertScore !== null && (
                          <span className="text-danger"> — {liveAlertScore.toFixed(1)}%</span>
                        )}
                      </p>
                      <p className="mt-0.5 text-[11px] text-muted-foreground">
                        The Morph engine has flagged this voice stream.
                      </p>
                    </div>
                    <button
                      onClick={() => setLiveAlertOpen(false)}
                      className="rounded-md p-1 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
                      aria-label="Dismiss alert and continue monitoring"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>
                )}
                <RiskTimeline windows={live.windows} />
                {live.windows.length > 0 && (
                  <p className="mt-2 text-[11px] text-muted-foreground/60">
                    {liveStatus === "live"
                      ? "Streaming live model scores — green is low risk, red is high risk."
                      : "Last session frozen — press Start Live Detection for a new session."}
                  </p>
                )}
              </div>

              {/* Start / Stop */}
              <div className="flex flex-col items-center gap-2 pt-1">
                {live.isStreaming || liveStarting ? (
                  <button
                    onClick={handleStopLive}
                    className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-danger px-8 py-3 text-sm font-semibold text-white transition-all hover:bg-danger/90 sm:w-auto sm:min-w-64"
                  >
                    {liveStarting && live.windows.length === 0 ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Square className="h-4 w-4" />
                    )}
                    {liveStarting && live.windows.length === 0
                      ? "Connecting…"
                      : "Stop Live Detection"}
                  </button>
                ) : (
                  <button
                    onClick={handleStartLive}
                    className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-primary px-8 py-3 text-sm font-semibold text-primary-foreground shadow-[0_0_28px_-6px_rgba(6,214,160,0.5)] transition-all hover:bg-primary/90 hover:shadow-[0_0_36px_-6px_rgba(6,214,160,0.65)] sm:w-auto sm:min-w-64"
                  >
                    <Mic className="h-4 w-4" />
                    Start Live Detection
                  </button>
                )}
                <p className="text-[11px] text-muted-foreground/60">
                  Microphone → WebSocket /ws/detect → FastAPI → XGBoost model
                </p>
              </div>
            </div>
          </motion.section>

          {/* ═══════════════════════════════════════════════════
              2. UPLOAD RECORDING
              ═══════════════════════════════════════════════════ */}
          <motion.section
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.1 }}
            aria-label="Analyze recording"
            className="rounded-2xl border border-border bg-card px-5 py-5 sm:px-7 sm:py-6"
          >
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm font-bold uppercase tracking-[0.18em]">
                Analyze Recording
              </h2>
              <select
                value={selectedModel}
                onChange={(e) =>
                  setSelectedModel(e.target.value as "v2_robust" | "w2v2_aasist")
                }
                className="ml-auto rounded-md border border-border bg-background px-2 py-1.5 text-xs font-medium"
                aria-label="Select detection model"
              >
                <option value="v2_robust">XGBoost V2 Robust</option>
                <option value="w2v2_aasist">W2V2-AASIST</option>
              </select>
            </div>
            <p className="mt-1.5 text-sm text-muted-foreground">
              Upload an audio recording to check whether the voice appears
              authentic or synthetically generated.
            </p>

            <div className="mt-4">
              {!selectedFile ? (
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="flex w-full flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-border bg-background/40 px-4 py-8 transition-colors hover:border-primary/40 hover:bg-primary/5"
                >
                  <Upload className="h-6 w-6 text-muted-foreground" />
                  <span className="text-sm font-semibold">Upload Audio</span>
                  <span className="text-[11px] text-muted-foreground/70">
                    {SUPPORTED_LABEL}
                  </span>
                </button>
              ) : (
                <div className="rounded-xl border border-border bg-background/40 px-4 py-3">
                  <div className="flex items-center gap-2">
                    <FileAudio className="h-4 w-4 shrink-0 text-muted-foreground" />
                    <span className="truncate text-sm font-medium">
                      {selectedFile.name}
                    </span>
                    <button
                      onClick={handleClearUpload}
                      className="ml-auto rounded-md p-1 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
                      aria-label="Remove file"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>
                  <div className="mt-3 flex flex-col gap-2 sm:flex-row">
                    <button
                      onClick={handleAnalyzeUpload}
                      disabled={uploading}
                      className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-primary px-4 py-2.5 text-sm font-semibold text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-60"
                    >
                      {uploading ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <Shield className="h-4 w-4" />
                      )}
                      {uploading ? "Analyzing…" : "Run Detection"}
                    </button>
                    <button
                      onClick={() => fileInputRef.current?.click()}
                      disabled={uploading}
                      className="inline-flex items-center justify-center gap-2 rounded-lg border border-border bg-card px-4 py-2.5 text-sm font-semibold transition-colors hover:bg-secondary disabled:opacity-60"
                    >
                      <Upload className="h-4 w-4" />
                      Choose different file
                    </button>
                  </div>
                </div>
              )}
              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*,.wav,.flac,.webm,.ogg,.mp3"
                className="hidden"
                onChange={handleFileSelect}
              />
              {!selectedFile && (
                <p className="mt-2 text-center text-[11px] text-muted-foreground/60">
                  {SUPPORTED_LABEL}
                </p>
              )}
            </div>

            {/* Upload result — real backend verdict only */}
            {(uploading || uploadError || uploadResult) && (
              <div className="mt-4">
                {uploading && !uploadResult && (
                  <div className="flex items-center justify-center gap-2 rounded-xl border border-border bg-background/40 py-8">
                    <Loader2 className="h-4 w-4 animate-spin text-primary" />
                    <p className="text-sm text-muted-foreground">
                      Analyzing recording…
                    </p>
                  </div>
                )}
                {uploadError && !uploading && (
                  <div className="flex items-center gap-2 rounded-xl border border-danger/30 bg-danger/10 px-4 py-3">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-danger" />
                    <p className="text-xs text-danger">{uploadError}</p>
                  </div>
                )}
                {uploadResult && (
                  <div className="space-y-4">
                    <div
                      className={`flex items-center gap-3 rounded-xl border px-4 py-3 ${uploadTone.chip}`}
                    >
                      {uploadResult.verdict === "REAL" ? (
                        <ShieldCheck className="h-5 w-5" />
                      ) : (
                        <AlertTriangle className="h-5 w-5" />
                      )}
                      <div>
                        <p className="text-sm font-bold">
                          {uploadResult.verdict === "REAL"
                            ? "REAL VOICE"
                            : "SYNTHETIC VOICE"}
                        </p>
                        <p className="text-xs opacity-80">
                          Risk score {uploadResult.risk_score.toFixed(1)}% ·
                          Model {uploadResult.model_version}
                        </p>
                      </div>
                      <span className="ml-auto text-xl font-bold">
                        {uploadResult.risk_score.toFixed(0)}%
                      </span>
                    </div>
                    {uploadWindows ? (
                      <div className="space-y-3">
                        <RiskTimeline windows={uploadWindows.windows} />
                        <p className="text-[11px] text-muted-foreground/60">
                          {uploadWindows.windows.length} ×{" "}
                          {uploadWindows.window_sec}s windows · Aggregated
                          verdict {uploadWindows.verdict} (
                          {uploadWindows.aggregation.risk_level})
                        </p>
                      </div>
                    ) : (
                      <div className="grid gap-2 sm:grid-cols-3">
                        <div className="rounded-lg bg-background/50 px-3 py-2">
                          <p className="text-[10px] uppercase text-muted-foreground">
                            Real prob
                          </p>
                          <p className="text-sm font-semibold">
                            {(uploadResult.real_probability * 100).toFixed(1)}%
                          </p>
                        </div>
                        <div className="rounded-lg bg-background/50 px-3 py-2">
                          <p className="text-[10px] uppercase text-muted-foreground">
                            Fake prob
                          </p>
                          <p className="text-sm font-semibold">
                            {(uploadResult.fake_probability * 100).toFixed(1)}%
                          </p>
                        </div>
                        <div className="rounded-lg bg-background/50 px-3 py-2">
                          <p className="text-[10px] uppercase text-muted-foreground">
                            Features
                          </p>
                          <p className="text-sm font-semibold">
                            {uploadResult.feature_count}
                          </p>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </motion.section>
        </div>
      </PageContainer>
      <Footer />
    </>
  );
}
