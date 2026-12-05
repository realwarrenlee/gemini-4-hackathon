import { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Mic,
  MicOff,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
  XCircle,
} from 'lucide-react';
import type {
  FloorplanGeometry,
  OptimizeStepEvent,
  OptimizeStepStatus,
  RouterNode,
  SimulationResponse,
  VoiceCommandResponse,
} from '../types';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Input } from '@/components/ui/input';
import { Separator } from '@/components/ui/separator';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Orb, type AgentState } from '@/components/ui/orb';
import { LiveWaveform } from '@/components/ui/live-waveform';

export interface ControlDrawerProps {
  floorplan: FloorplanGeometry | null;
  nodes: RouterNode[];
  baselineSim: SimulationResponse | null;
  currentSim: SimulationResponse | null;
  isOptimizing: boolean;
  optimizeSteps: OptimizeStepEvent[];
  engineUsed: string | null;
  voiceLoading: boolean;
  voiceResponse: VoiceCommandResponse | null;
  voiceError: string | null;
  onOptimize: () => void;
  onCancelOptimize: () => void;
  onResetToOneRouter: () => void;
  onSendVoiceCommand: (input: { text?: string; audioBlob?: Blob }) => void;
}

const STATUS_BADGE_VARIANT: Record<
  OptimizeStepStatus,
  'secondary' | 'destructive' | 'success' | 'default'
> = {
  info: 'secondary',
  fail: 'destructive',
  pass: 'success',
  done: 'default',
};

const PLAIN_GATE_NAMES: Record<string, string> = {
  'Target Zone SLA': 'Priority zones fast enough',
  'Whole-Home Coverage': 'Every room covered',
  'Physical Placement DRC': 'Router fits on a real wall',
  'IMDA SG & Physics Sanity': 'Safe & legal signal power',
};

export function ControlDrawer({
  floorplan,
  nodes,
  baselineSim,
  currentSim,
  isOptimizing,
  optimizeSteps,
  voiceLoading,
  voiceResponse,
  voiceError,
  onOptimize,
  onCancelOptimize,
  onResetToOneRouter,
  onSendVoiceCommand,
}: ControlDrawerProps) {
  const [textInput, setTextInput] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [isMuted, setIsMuted] = useState(false);
  const [activeTab, setActiveTab] = useState<'agent' | 'checks'>('checks');

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recordStartRef = useRef<number>(0);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const logEndRef = useRef<HTMLDivElement | null>(null);

  // Switch to Agent tab automatically when optimization starts
  useEffect(() => {
    if (isOptimizing) {
      setActiveTab('agent');
    }
  }, [isOptimizing]);

  // Auto-scroll SSE log as new events stream in
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [optimizeSteps.length]);

  // Auto-play TTS audio when voiceResponse arrives
  useEffect(() => {
    if (!voiceResponse?.tts_audio_base64 || isMuted) return;
    playTts(voiceResponse.tts_audio_base64, voiceResponse.tts_mime_type || 'audio/wav');
  }, [voiceResponse, isMuted]);

  // Cleanup MediaRecorder on unmount
  useEffect(() => {
    return () => {
      const rec = mediaRecorderRef.current;
      if (rec && rec.state !== 'inactive') {
        rec.stop();
      }
      if (audioElRef.current) {
        audioElRef.current.pause();
      }
    };
  }, []);

  const playTts = (base64: string, mimeType: string) => {
    try {
      if (audioElRef.current) {
        audioElRef.current.pause();
      }
      const src = base64.startsWith('data:') ? base64 : `data:${mimeType};base64,${base64}`;
      const audio = new Audio(src);
      audioElRef.current = audio;
      audio.onplay = () => setIsSpeaking(true);
      audio.onended = () => setIsSpeaking(false);
      audio.onpause = () => setIsSpeaking(false);
      audio.onerror = () => setIsSpeaking(false);
      void audio.play().catch(() => {
        setIsSpeaking(false);
      });
    } catch {
      setIsSpeaking(false);
    }
  };

  const startRecording = async () => {
    if (isRecording || voiceLoading) return;
    setMicError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setMicError('Microphone unavailable in this browser.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const preferredTypes = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'];
      const mimeType = preferredTypes.find((t) => MediaRecorder.isTypeSupported(t)) || '';
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      audioChunksRef.current = [];
      recorder.ondataavailable = (evt) => {
        if (evt.data.size > 0) audioChunksRef.current.push(evt.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        const blob = new Blob(audioChunksRef.current, {
          type: recorder.mimeType || 'audio/webm',
        });
        if (blob.size > 0) {
          onSendVoiceCommand({ audioBlob: blob });
        }
      };

      mediaRecorderRef.current = recorder;
      recordStartRef.current = Date.now();
      recorder.start();
      setIsRecording(true);
    } catch (err) {
      setMicError(
        err instanceof Error ? `Mic access denied: ${err.message}` : 'Could not access microphone.',
      );
    }
  };

  const stopRecording = () => {
    const rec = mediaRecorderRef.current;
    if (rec && rec.state !== 'inactive') {
      rec.stop();
    }
    setIsRecording(false);
  };

  const handleOrbPointerDown = () => {
    if (isRecording) {
      stopRecording();
      return;
    }
    void startRecording();
  };

  const handleOrbPointerUp = () => {
    if (!isRecording) return;
    if (Date.now() - recordStartRef.current > 350) {
      stopRecording();
    }
  };

  const handleTextSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = textInput.trim();
    if (!trimmed || voiceLoading) return;
    onSendVoiceCommand({ text: trimmed });
    setTextInput('');
  };

  const agentState: AgentState = isRecording
    ? 'listening'
    : voiceLoading
      ? 'thinking'
      : isSpeaking
        ? 'talking'
        : null;

  const orbColors: [string, string] = isRecording
    ? ['#059669', '#34d399']
    : voiceLoading
      ? ['#0284c7', '#38bdf8']
      : ['#0d9488', '#475569'];

  const scorecard = currentSim?.scorecard ?? null;
  const passedCount = scorecard ? scorecard.gates.filter((g) => g.passed).length : 0;
  const totalGates = scorecard ? scorecard.gates.length : 4;
  const coveragePct = scorecard ? scorecard.habitable_coverage_pct : null;
  const baselineCoveragePct = baselineSim?.scorecard.habitable_coverage_pct ?? null;
  const avgMbps = scorecard ? scorecard.avg_target_mbps : null;

  return (
    <aside className="flex h-full w-full shrink-0 flex-col border-l bg-background md:w-[360px] xl:w-[380px]">
      {/* Top Action + Clean KPIs */}
      <div className="space-y-3 p-4">
        <div className="flex items-center gap-2">
          {isOptimizing ? (
            <Button
              variant="destructive"
              className="flex-1"
              onClick={onCancelOptimize}
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              <span>Stop Agent</span>
            </Button>
          ) : (
            <Button
              className="flex-1"
              disabled={!floorplan}
              onClick={onOptimize}
            >
              <Sparkles className="h-4 w-4" />
              <span>Fix my Wi-Fi</span>
            </Button>
          )}

          <Button
            variant="outline"
            size="icon"
            className="h-9 w-9"
            disabled={!floorplan || isOptimizing}
            onClick={onResetToOneRouter}
            title="Reset router position"
            aria-label="Reset router position"
          >
            <RotateCcw className="h-4 w-4" />
          </Button>
        </div>

        {/* Minimal 3-stat strip */}
        <div className="grid grid-cols-3 divide-x rounded-lg border bg-muted/30 py-2.5 text-center">
          <div className="px-2">
            <p className="text-[11px] text-muted-foreground">Coverage</p>
            <p className="mt-0.5 text-sm font-semibold tabular-nums">
              {coveragePct !== null ? `${coveragePct.toFixed(1)}%` : '--'}
            </p>
            {baselineCoveragePct !== null &&
              coveragePct !== null &&
              Math.abs(coveragePct - baselineCoveragePct) >= 0.5 && (
                <p
                  className={`text-[10px] tabular-nums ${
                    coveragePct >= baselineCoveragePct ? 'text-emerald-600' : 'text-destructive'
                  }`}
                >
                  from {baselineCoveragePct.toFixed(0)}%
                </p>
              )}
          </div>

          <div className="px-2">
            <p className="text-[11px] text-muted-foreground">Avg Speed</p>
            <p className="mt-0.5 text-sm font-semibold tabular-nums">
              {avgMbps !== null ? `${Math.round(avgMbps)} Mbps` : '--'}
            </p>
          </div>

          <div className="px-2">
            <p className="text-[11px] text-muted-foreground">Dead Zones</p>
            <p
              className={`mt-0.5 text-sm font-semibold tabular-nums ${
                scorecard && scorecard.dead_zone_pct > 8 ? 'text-destructive' : 'text-emerald-600'
              }`}
            >
              {scorecard ? `${scorecard.dead_zone_pct.toFixed(1)}%` : '--'}
            </p>
          </div>
        </div>
      </div>

      <Separator />

      {/* ElevenLabs UI Voice Section */}
      <div className="space-y-3 p-4">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium text-muted-foreground">Voice Assistant</span>
          <div className="flex items-center gap-1">
            {voiceResponse?.tts_audio_base64 && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 px-2 text-xs text-muted-foreground"
                onClick={() =>
                  playTts(
                    voiceResponse.tts_audio_base64!,
                    voiceResponse.tts_mime_type || 'audio/wav',
                  )
                }
              >
                Replay
              </Button>
            )}
            <Button
              variant="ghost"
              size="icon"
              className="h-7 w-7 text-muted-foreground"
              onClick={() => {
                setIsMuted((m) => !m);
                if (!isMuted && audioElRef.current) audioElRef.current.pause();
              }}
              title={isMuted ? 'Unmute' : 'Mute'}
              aria-label={isMuted ? 'Unmute' : 'Mute'}
            >
              {isMuted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
            </Button>
          </div>
        </div>

        {/* ElevenLabs Orb + LiveWaveform */}
        <div className="flex flex-col items-center rounded-xl border bg-muted/20 px-4 py-4">
          <button
            type="button"
            disabled={!floorplan || voiceLoading}
            onPointerDown={handleOrbPointerDown}
            onPointerUp={handleOrbPointerUp}
            className="group relative h-24 w-24 rounded-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50 cursor-pointer"
            title="Click or hold to speak"
          >
            <div className="h-full w-full overflow-hidden rounded-full bg-background shadow-sm ring-1 ring-border transition-transform group-hover:scale-[1.02] group-active:scale-[0.98]">
              <Orb
                agentState={agentState}
                colors={orbColors}
                className="h-full w-full"
              />
            </div>
            <span className="pointer-events-none absolute bottom-0 right-0 flex h-7 w-7 items-center justify-center rounded-full border bg-background text-foreground shadow-xs">
              {isRecording ? (
                <MicOff className="h-3.5 w-3.5 text-destructive" />
              ) : (
                <Mic className="h-3.5 w-3.5" />
              )}
            </span>
          </button>

          <p className="mt-2.5 text-xs font-medium text-foreground">
            {isRecording
              ? 'Listening...'
              : voiceLoading
                ? 'Thinking...'
                : isSpeaking
                  ? 'Speaking...'
                  : 'Click or hold orb to speak'}
          </p>

          {(isRecording || voiceLoading) && (
            <div className="mt-2 w-full max-w-[220px]">
              <LiveWaveform
                active={isRecording}
                processing={voiceLoading}
                height={28}
                barWidth={3}
                barGap={2}
                barRadius={2}
                barColor="#18181b"
                mode="static"
                fadeEdges
              />
            </div>
          )}
        </div>

        {/* Clean text command input */}
        <form onSubmit={handleTextSubmit} className="flex items-center gap-2">
          <Input
            type="text"
            value={textInput}
            disabled={!floorplan || voiceLoading}
            onChange={(e) => setTextInput(e.target.value)}
            placeholder="Type a command (e.g. switch to 6GHz)..."
            className="h-8 text-xs"
          />
          <Button
            type="submit"
            size="icon"
            variant="outline"
            disabled={!floorplan || voiceLoading || !textInput.trim()}
            aria-label="Send command"
          >
            <Send className="h-3.5 w-3.5" />
          </Button>
        </form>

        {voiceResponse && (
          <div className="rounded-lg border bg-muted/40 p-2.5 text-xs">
            <p className="font-medium text-foreground">&ldquo;{voiceResponse.transcript}&rdquo;</p>
            <p className="mt-1 leading-relaxed text-muted-foreground">
              {voiceResponse.summary_text}
            </p>
          </div>
        )}

        {(micError || voiceError) && (
          <p className="rounded-md border border-destructive/30 bg-destructive/5 px-2.5 py-1.5 text-xs text-destructive">
            {micError || voiceError}
          </p>
        )}
      </div>

      <Separator />

      {/* Tabbed Agent Log & RF Checks */}
      <Tabs
        value={activeTab}
        onValueChange={(v) => setActiveTab(v as 'agent' | 'checks')}
        className="flex min-h-0 flex-1 flex-col p-4"
      >
        <TabsList className="grid w-full grid-cols-2">
          <TabsTrigger value="checks" className="tabular-nums">
            Checks ({passedCount}/{totalGates})
          </TabsTrigger>
          <TabsTrigger value="agent" className="tabular-nums">
            Agent Log {optimizeSteps.length > 0 ? `(${optimizeSteps.length})` : ''}
          </TabsTrigger>
        </TabsList>

        <TabsContent value="checks" className="min-h-0 flex-1 overflow-y-auto pr-1">
          <div className="space-y-2 pt-1">
            {scorecard ? (
              scorecard.gates.map((gate) => (
                <div
                  key={gate.gate_id}
                  className="flex items-start justify-between gap-3 rounded-lg border bg-background p-2.5 text-xs"
                >
                  <div className="flex items-start gap-2 min-w-0">
                    {gate.passed ? (
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-600" />
                    ) : (
                      <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-destructive" />
                    )}
                    <div className="min-w-0">
                      <p className="font-medium leading-tight">
                        {PLAIN_GATE_NAMES[gate.name] ?? gate.name}
                      </p>
                      <p className="mt-0.5 text-[11px] text-muted-foreground">{gate.detail}</p>
                    </div>
                  </div>
                  <div className="shrink-0 text-right font-mono text-[11px] tabular-nums">
                    <p className={gate.passed ? 'text-emerald-600 font-medium' : 'text-destructive font-medium'}>
                      {gate.measured_value}
                    </p>
                    <p className="text-[10px] text-muted-foreground">{gate.threshold}</p>
                  </div>
                </div>
              ))
            ) : (
              <p className="py-8 text-center text-xs text-muted-foreground">
                Waiting for simulation...
              </p>
            )}
          </div>
        </TabsContent>

        <TabsContent value="agent" className="min-h-0 flex-1 overflow-y-auto pr-1">
          <div className="space-y-2 pt-1">
            {optimizeSteps.length === 0 ? (
              <p className="py-8 text-center text-xs text-muted-foreground">
                Click Fix my Wi-Fi to run verification steps.
              </p>
            ) : (
              optimizeSteps.map((evt, idx) => (
                <div
                  key={`${evt.step}-${evt.phase}-${idx}`}
                  className="rounded-lg border bg-background p-2.5 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <Badge
                        variant={STATUS_BADGE_VARIANT[evt.status] ?? 'secondary'}
                        className="px-1.5 py-0 text-[10px] uppercase"
                      >
                        {evt.status}
                      </Badge>
                      <span className="truncate font-medium">{evt.phase}</span>
                    </div>
                    <span className="shrink-0 font-mono text-[10px] text-muted-foreground">
                      #{evt.step}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-muted-foreground">
                    {evt.message}
                  </p>
                </div>
              ))
            )}
            <div ref={logEndRef} />
          </div>
        </TabsContent>
      </Tabs>
    </aside>
  );
}
