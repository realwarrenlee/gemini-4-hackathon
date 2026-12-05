import {
  Box,
  DoorClosed,
  DoorOpen,
  Square,
  Upload,
  Zap,
} from 'lucide-react';
import type { PresetSummary } from '../types';
import type { HealthResponse } from '../api/client';
import { Button } from '@/components/ui/button';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';

export type ViewMode = 'waves' | 'heatmap' | 'split';
export type DimensionMode = '2d' | '3d';

export interface TopBarProps {
  health: HealthResponse | null;
  presets: PresetSummary[];
  activePresetId: string;
  bandGHz: number;
  viewMode: ViewMode;
  dimensionMode: DimensionMode;
  allDoorsOpen: boolean;
  hasDoors: boolean;
  isLoadingPreset: boolean;
  onSelectPreset: (presetId: string) => void;
  onOpenUpload: () => void;
  onChangeBand: (band: number) => void;
  onChangeViewMode: (mode: ViewMode) => void;
  onChangeDimensionMode: (mode: DimensionMode) => void;
  onPulseSignal: () => void;
  onToggleAllDoors: () => void;
}

const FALLBACK_PRESETS: PresetSummary[] = [
  { id: 'hdb-4room-bto', name: '4-Room HDB BTO', subtitle: 'Bomb Shelter', area_sqm: 93 },
  { id: 'hdb-5room-study', name: '5-Room HDB Resale + Study', subtitle: 'Corner Shelter', area_sqm: 113 },
];

export function TopBar({
  health,
  presets,
  activePresetId,
  bandGHz,
  viewMode,
  dimensionMode,
  allDoorsOpen,
  hasDoors,
  isLoadingPreset,
  onSelectPreset,
  onOpenUpload,
  onChangeBand,
  onChangeViewMode,
  onChangeDimensionMode,
  onPulseSignal,
  onToggleAllDoors,
}: TopBarProps) {
  const displayPresets = presets.length > 0 ? presets : FALLBACK_PRESETS;
  const bandKey = Math.abs(bandGHz - 2.4) < 0.15 ? '2.4' : Math.abs(bandGHz - 6.0) < 0.15 ? '6.0' : '5.0';

  return (
    <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b bg-background px-4">
      {/* Left: Brand + Preset Selector + Upload */}
      <div className="flex items-center gap-3">
        <span
          className="text-xl font-bold tracking-tight select-none"
          style={{ fontFamily: "'Space Grotesk', sans-serif" }}
        >
          DeadZone
        </span>

        <Select
          value={displayPresets.some((p) => p.id === activePresetId) ? activePresetId : undefined}
          onValueChange={onSelectPreset}
          disabled={isLoadingPreset}
        >
          <SelectTrigger className="w-[205px]">
            <SelectValue placeholder="Custom Floorplan" />
          </SelectTrigger>
          <SelectContent>
            {displayPresets.map((preset) => (
              <SelectItem key={preset.id} value={preset.id}>
                {preset.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>

        <Button variant="outline" size="sm" onClick={onOpenUpload}>
          <Upload className="h-3.5 w-3.5" />
          <span>Upload</span>
        </Button>

        {health && !health.gemini_configured && (
          <span
            className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-800"
            title="Gemini API key not configured — running in local physics fallback mode"
          >
            <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
            Local Mode
          </span>
        )}
      </div>

      {/* Right: Band + View Mode + Doors + Pulse */}
      <div className="flex items-center gap-2.5">
        <Tabs value={bandKey} onValueChange={(v) => onChangeBand(parseFloat(v))}>
          <TabsList>
            <TabsTrigger value="2.4" className="tabular-nums">2.4 GHz</TabsTrigger>
            <TabsTrigger value="5.0" className="tabular-nums">5 GHz</TabsTrigger>
            <TabsTrigger value="6.0" className="tabular-nums">6 GHz</TabsTrigger>
          </TabsList>
        </Tabs>

        <Tabs value={viewMode} onValueChange={(v) => onChangeViewMode(v as ViewMode)}>
          <TabsList>
            <TabsTrigger value="waves">Waves</TabsTrigger>
            <TabsTrigger value="heatmap">Heatmap</TabsTrigger>
            <TabsTrigger value="split">Compare</TabsTrigger>
          </TabsList>
        </Tabs>

        <Tabs value={dimensionMode} onValueChange={(v) => onChangeDimensionMode(v as DimensionMode)}>
          <TabsList>
            <TabsTrigger value="2d" className="gap-1">
              <Square className="h-3.5 w-3.5" />
              <span>2D</span>
            </TabsTrigger>
            <TabsTrigger value="3d" className="gap-1">
              <Box className="h-3.5 w-3.5" />
              <span>3D</span>
            </TabsTrigger>
          </TabsList>
        </Tabs>

        {hasDoors && (
          <Button
            variant="outline"
            size="sm"
            onClick={onToggleAllDoors}
            title="Toggle all interior doors"
          >
            {allDoorsOpen ? (
              <>
                <DoorOpen className="h-3.5 w-3.5" />
                <span>Doors Open</span>
              </>
            ) : (
              <>
                <DoorClosed className="h-3.5 w-3.5" />
                <span>Doors Closed</span>
              </>
            )}
          </Button>
        )}

        <Button
          variant="outline"
          size="icon"
          onClick={onPulseSignal}
          title="Pulse RF wave"
          aria-label="Pulse RF wave"
        >
          <Zap className="h-3.5 w-3.5" />
        </Button>
      </div>
    </header>
  );
}
