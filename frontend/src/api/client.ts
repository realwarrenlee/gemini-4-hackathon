import type {
  FloorplanGeometry,
  OptimizeRequest,
  OptimizeStepEvent,
  PresetSummary,
  SampleFloorplanInfo,
  SimulateRequest,
  SimulationResponse,
  VoiceCommandRequest,
  VoiceCommandResponse,
} from '../types';

export interface HealthResponse {
  status: string;
  gemini_configured: boolean;
  auth_mode: string;
  models: Record<string, string>;
}

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const text = await res.text();
    if (!text) return `HTTP ${res.status} ${res.statusText}`;
    try {
      const json = JSON.parse(text) as { detail?: string; message?: string };
      return json.detail || json.message || text;
    } catch {
      return text;
    }
  } catch {
    return `HTTP ${res.status} ${res.statusText}`;
  }
}

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<HealthResponse>;
}

export async function getPresets(): Promise<PresetSummary[]> {
  const res = await fetch('/api/presets');
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<PresetSummary[]>;
}

export async function getPreset(id: string): Promise<FloorplanGeometry> {
  const res = await fetch(`/api/presets/${encodeURIComponent(id)}`);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<FloorplanGeometry>;
}

export async function getSamples(): Promise<SampleFloorplanInfo[]> {
  const res = await fetch('/api/samples');
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<SampleFloorplanInfo[]>;
}

export async function simulate(
  req: SimulateRequest,
  signal?: AbortSignal,
): Promise<SimulationResponse> {
  const res = await fetch('/api/simulate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    signal,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<SimulationResponse>;
}

export async function vectorizeFloorplan(input: {
  file?: File;
  sampleFilename?: string;
}): Promise<FloorplanGeometry> {
  const formData = new FormData();
  if (input.file) {
    formData.append('file', input.file);
  } else if (input.sampleFilename) {
    formData.append('sample_filename', input.sampleFilename);
  } else {
    throw new Error('Either a file or a sample filename must be provided.');
  }

  const res = await fetch('/api/vision/vectorize', {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<FloorplanGeometry>;
}

export async function streamOptimize(
  req: OptimizeRequest,
  onEvent: (event: OptimizeStepEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch('/api/optimize/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(req),
    signal,
  });

  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }

  if (!res.body) {
    throw new Error('Streaming response body is unavailable.');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const processLine = (rawLine: string) => {
    const line = rawLine.trim();
    if (!line || line.startsWith(':')) return;
    if (line.startsWith('data:')) {
      const payload = line.slice(5).trim();
      if (!payload || payload === '[DONE]') return;
      try {
        const parsed = JSON.parse(payload) as OptimizeStepEvent;
        onEvent(parsed);
      } catch (err) {
        console.warn('Failed to parse SSE OptimizeStepEvent:', payload, err);
      }
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? '';
      for (const line of lines) {
        processLine(line);
      }
    }
    if (buffer.trim()) {
      processLine(buffer);
    }
  } finally {
    reader.releaseLock();
  }
}

export async function sendVoiceCommand(
  payload: VoiceCommandRequest,
  audioBlob?: Blob,
): Promise<VoiceCommandResponse> {
  const formData = new FormData();
  formData.append('payload', JSON.stringify(payload));
  if (audioBlob) {
    const ext = audioBlob.type.includes('mp4')
      ? 'm4a'
      : audioBlob.type.includes('ogg')
        ? 'ogg'
        : audioBlob.type.includes('wav')
          ? 'wav'
          : 'webm';
    formData.append('audio', audioBlob, `voice_command.${ext}`);
  }

  const res = await fetch('/api/voice/command', {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<VoiceCommandResponse>;
}
