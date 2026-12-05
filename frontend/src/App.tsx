import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, Loader2 } from 'lucide-react';
import type {
  FloorplanGeometry,
  OptimizeStepEvent,
  PresetSummary,
  RouterNode,
  SimulationResponse,
  VoiceCommandResponse,
  WallMaterial,
} from './types';
import {
  getHealth,
  getPreset,
  getPresets,
  sendVoiceCommand,
  simulate,
  streamOptimize,
  type HealthResponse,
} from './api/client';
import { TopBar, type DimensionMode, type ViewMode } from './components/TopBar';
import { ControlDrawer } from './components/ControlDrawer';
import { UploadModal } from './components/UploadModal';
import { RFCanvas } from './components/RFCanvas';
import { RFCanvas3D } from './components/RFCanvas3D';

const DEFAULT_PRESET_ID = 'hdb-4room-bto';

const WALL_MATERIAL_CYCLE: WallMaterial[] = [
  'reinforced_concrete_shelter',
  'structural_concrete',
  'brick',
  'drywall',
  'glass',
];

function createPrimaryNode(fp: FloorplanGeometry, bandGHz: number): RouterNode {
  return {
    id: 'router-primary',
    label: 'Wi-Fi Router',
    x: fp.constraints.fixed_ont[0],
    y: fp.constraints.fixed_ont[1],
    is_primary: true,
    tx_power_dbm: 20,
    band_ghz: bandGHz,
  };
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [activePresetId, setActivePresetId] = useState<string>(DEFAULT_PRESET_ID);
  const [floorplan, setFloorplan] = useState<FloorplanGeometry | null>(null);
  const [nodes, setNodes] = useState<RouterNode[]>([]);
  const [baselineSim, setBaselineSim] = useState<SimulationResponse | null>(null);
  const [currentSim, setCurrentSim] = useState<SimulationResponse | null>(null);
  const [bandGHz, setBandGHz] = useState<number>(5.0);
  const [viewMode, setViewMode] = useState<ViewMode>('waves');
  const [dimensionMode, setDimensionMode] = useState<DimensionMode>('2d');
  const [pulseTrigger, setPulseTrigger] = useState<number>(0);

  const [isLoadingPreset, setIsLoadingPreset] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState<boolean>(false);

  const [isOptimizing, setIsOptimizing] = useState<boolean>(false);
  const [optimizeSteps, setOptimizeSteps] = useState<OptimizeStepEvent[]>([]);
  const [interactionId, setInteractionId] = useState<string | null>(null);
  const [engineUsed, setEngineUsed] = useState<string | null>(null);

  const [voiceLoading, setVoiceLoading] = useState<boolean>(false);
  const [voiceResponse, setVoiceResponse] = useState<VoiceCommandResponse | null>(null);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const simAbortRef = useRef<AbortController | null>(null);
  const optAbortRef = useRef<AbortController | null>(null);
  const simTimerRef = useRef<number | null>(null);
  const skipNextSimDebounceRef = useRef<boolean>(false);

  const applyNewFloorplan = useCallback(
    async (fp: FloorplanGeometry, presetId: string, band: number) => {
      optAbortRef.current?.abort();
      setIsOptimizing(false);
      setOptimizeSteps([]);
      setInteractionId(null);
      setEngineUsed(null);
      setVoiceResponse(null);
      setVoiceError(null);
      setLoadError(null);

      const initialNodes = [createPrimaryNode(fp, band)];
      skipNextSimDebounceRef.current = true;
      setActivePresetId(presetId);
      setFloorplan(fp);
      setNodes(initialNodes);
      setPulseTrigger((p) => p + 1);

      try {
        const sim = await simulate({
          floorplan: fp,
          nodes: initialNodes,
          band_ghz: band,
        });
        setBaselineSim(sim);
        setCurrentSim(sim);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : 'Simulation failed.');
      }
    },
    [],
  );

  // Initial mount: fetch health, presets, and load default 4-Room HDB BTO preset
  useEffect(() => {
    let cancelled = false;

    void getHealth()
      .then((h) => {
        if (!cancelled) setHealth(h);
      })
      .catch(() => {
        // Backend may still be booting
      });

    const bootstrap = async () => {
      setIsLoadingPreset(true);
      setLoadError(null);
      try {
        const presetList = await getPresets().catch(() => [] as PresetSummary[]);
        if (!cancelled && presetList.length > 0) {
          setPresets(presetList);
        }

        let fp: FloorplanGeometry;
        let chosenId = DEFAULT_PRESET_ID;
        try {
          fp = await getPreset(DEFAULT_PRESET_ID);
        } catch {
          if (presetList.length > 0) {
            chosenId = presetList[0].id;
            fp = await getPreset(chosenId);
          } else {
            throw new Error('Could not load default floorplan preset from backend.');
          }
        }

        if (!cancelled) {
          await applyNewFloorplan(fp, chosenId, 5.0);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(
            err instanceof Error ? err.message : 'Failed to connect to DeadZone backend.',
          );
        }
      } finally {
        if (!cancelled) setIsLoadingPreset(false);
      }
    };

    void bootstrap();

    return () => {
      cancelled = true;
      simAbortRef.current?.abort();
      optAbortRef.current?.abort();
      if (simTimerRef.current !== null) window.clearTimeout(simTimerRef.current);
    };
  }, [applyNewFloorplan]);

  // Debounced live re-simulation (<80ms) whenever floorplan, nodes, or band changes
  useEffect(() => {
    if (!floorplan || nodes.length === 0) return;
    if (skipNextSimDebounceRef.current) {
      skipNextSimDebounceRef.current = false;
      return;
    }

    if (simTimerRef.current !== null) {
      window.clearTimeout(simTimerRef.current);
    }

    simTimerRef.current = window.setTimeout(() => {
      simAbortRef.current?.abort();
      const controller = new AbortController();
      simAbortRef.current = controller;

      const baseNode = createPrimaryNode(floorplan, bandGHz);
      const currentRouter = nodes[0];
      const isAtBaseline =
        Math.hypot(currentRouter.x - baseNode.x, currentRouter.y - baseNode.y) < 0.05;

      void simulate(
        {
          floorplan,
          nodes: [currentRouter],
          band_ghz: bandGHz,
        },
        controller.signal,
      )
        .then((sim) => {
          setCurrentSim(sim);
          if (isAtBaseline) {
            setBaselineSim(sim);
          } else {
            // Keep baseline (initial ONT spot) in sync with band/door/wall edits for Before/After split view
            void simulate(
              {
                floorplan,
                nodes: [baseNode],
                band_ghz: bandGHz,
              },
              controller.signal,
            )
              .then((baseSim) => setBaselineSim(baseSim))
              .catch(() => {
                // Ignore aborted baseline refresh
              });
          }
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === 'AbortError') return;
        });
    }, 50);

    return () => {
      if (simTimerRef.current !== null) {
        window.clearTimeout(simTimerRef.current);
      }
    };
  }, [floorplan, nodes, bandGHz]);

  const handleSelectPreset = async (presetId: string) => {
    if (isLoadingPreset) return;
    setIsLoadingPreset(true);
    setLoadError(null);
    try {
      const fp = await getPreset(presetId);
      await applyNewFloorplan(fp, presetId, bandGHz);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Failed to load preset.');
    } finally {
      setIsLoadingPreset(false);
    }
  };

  const handleUploadedFloorplan = (fp: FloorplanGeometry) => {
    void applyNewFloorplan(fp, fp.id || 'custom-upload', bandGHz);
  };

  const handleChangeBand = (nextBand: number) => {
    setBandGHz(nextBand);
    setNodes((prev) => prev.map((n) => ({ ...n, band_ghz: nextBand })));
    setPulseTrigger((p) => p + 1);
  };

  const handleToggleDoor = useCallback((doorId: string) => {
    setFloorplan((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        doors: prev.doors.map((d) => (d.id === doorId ? { ...d, is_open: !d.is_open } : d)),
      };
    });
    setPulseTrigger((p) => p + 1);
  }, []);

  const handleToggleAllDoors = () => {
    setFloorplan((prev) => {
      if (!prev || prev.doors.length === 0) return prev;
      const allOpen = prev.doors.every((d) => d.is_open);
      const nextOpen = !allOpen;
      return {
        ...prev,
        doors: prev.doors.map((d) => ({ ...d, is_open: nextOpen })),
      };
    });
    setPulseTrigger((p) => p + 1);
  };

  const handleCycleWallMaterial = useCallback((wallId: string) => {
    setFloorplan((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        walls: prev.walls.map((w) => {
          if (w.id !== wallId) return w;
          const idx = WALL_MATERIAL_CYCLE.indexOf(w.material);
          const nextMaterial = WALL_MATERIAL_CYCLE[(idx + 1) % WALL_MATERIAL_CYCLE.length];
          return { ...w, material: nextMaterial };
        }),
      };
    });
    setPulseTrigger((p) => p + 1);
  }, []);

  const handleMoveNode = useCallback((nodeId: string, x: number, y: number) => {
    setNodes((prev) =>
      prev.map((n) => (n.id === nodeId ? { ...n, x, y } : n)),
    );
  }, []);

  const handleResetToOneRouter = () => {
    if (!floorplan) return;
    optAbortRef.current?.abort();
    setIsOptimizing(false);
    setNodes([createPrimaryNode(floorplan, bandGHz)]);
    setPulseTrigger((p) => p + 1);
  };

  const runOptimization = useCallback(
    async (opts?: {
      instruction?: string;
      floorplanOverride?: FloorplanGeometry;
      bandOverride?: number;
    }) => {
      const targetFp = opts?.floorplanOverride ?? floorplan;
      const targetBand = opts?.bandOverride ?? bandGHz;
      if (!targetFp) return;

      optAbortRef.current?.abort();
      const controller = new AbortController();
      optAbortRef.current = controller;

      setIsOptimizing(true);
      setOptimizeSteps([]);

      try {
        await streamOptimize(
          {
            floorplan: targetFp,
            band_ghz: targetBand,
            previous_interaction_id: interactionId,
            user_instruction: opts?.instruction ?? null,
            use_managed_agent: true,
          },
          (evt) => {
            setOptimizeSteps((prev) => [...prev, evt]);
            if (evt.engine_used) {
              setEngineUsed(evt.engine_used);
            }
            if (evt.interaction_id) {
              setInteractionId(evt.interaction_id);
            }
            if (evt.candidate_nodes && evt.candidate_nodes.length > 0) {
              setNodes([evt.candidate_nodes[0]]);
              setPulseTrigger((p) => p + 1);
            }
          },
          controller.signal,
        );
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setOptimizeSteps((prev) => [
          ...prev,
          {
            step: prev.length + 1,
            phase: 'Error',
            message: err instanceof Error ? err.message : 'Optimization stream interrupted.',
            status: 'fail',
          },
        ]);
      } finally {
        setIsOptimizing(false);
      }
    },
    [floorplan, bandGHz, interactionId],
  );

  const handleCancelOptimize = () => {
    optAbortRef.current?.abort();
    setIsOptimizing(false);
  };

  const handleSendVoiceCommand = async (input: { text?: string; audioBlob?: Blob }) => {
    if (!floorplan) return;
    setVoiceLoading(true);
    setVoiceError(null);

    try {
      const res = await sendVoiceCommand(
        {
          floorplan,
          current_nodes: nodes,
          band_ghz: bandGHz,
          text: input.text ?? null,
          previous_interaction_id: interactionId,
        },
        input.audioBlob,
      );
      setVoiceResponse(res);

      let nextFloorplan = floorplan;
      let nextBand = bandGHz;
      let mutated = false;

      if (typeof res.updated_band_ghz === 'number' && res.updated_band_ghz > 0) {
        nextBand = res.updated_band_ghz;
        setBandGHz(nextBand);
        mutated = true;
      }

      if (res.toggled_doors && Object.keys(res.toggled_doors).length > 0) {
        const toggles = res.toggled_doors;
        nextFloorplan = {
          ...nextFloorplan,
          doors: nextFloorplan.doors.map((door) => {
            if (door.id in toggles) {
              return { ...door, is_open: toggles[door.id] };
            }
            const labelMatch = Object.keys(toggles).find(
              (k) => k.toLowerCase() === door.label.toLowerCase(),
            );
            if (labelMatch) {
              return { ...door, is_open: toggles[labelMatch] };
            }
            return door;
          }),
        };
        mutated = true;
      }

      if (res.updated_constraints) {
        nextFloorplan = {
          ...nextFloorplan,
          constraints: res.updated_constraints,
        };
        mutated = true;
      }

      if (nextFloorplan !== floorplan) {
        setFloorplan(nextFloorplan);
      }

      if (res.updated_nodes && res.updated_nodes.length > 0) {
        setNodes([res.updated_nodes[0]]);
        mutated = true;
      } else if (nextBand !== bandGHz) {
        setNodes((prev) => prev.map((n) => ({ ...n, band_ghz: nextBand })));
      }

      if (mutated) {
        setPulseTrigger((p) => p + 1);
      }

      if (res.route === 'reoptimize') {
        void runOptimization({
          instruction: res.transcript || input.text,
          floorplanOverride: nextFloorplan,
          bandOverride: nextBand,
        });
      }
    } catch (err) {
      setVoiceError(err instanceof Error ? err.message : 'Voice command failed.');
    } finally {
      setVoiceLoading(false);
    }
  };

  const hasDoors = Boolean(floorplan && floorplan.doors.length > 0);
  const allDoorsOpen = Boolean(floorplan && floorplan.doors.every((d) => d.is_open));

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-background text-foreground">
      <TopBar
        health={health}
        presets={presets}
        activePresetId={activePresetId}
        bandGHz={bandGHz}
        viewMode={viewMode}
        dimensionMode={dimensionMode}
        allDoorsOpen={allDoorsOpen}
        hasDoors={hasDoors}
        isLoadingPreset={isLoadingPreset}
        onSelectPreset={(id) => void handleSelectPreset(id)}
        onOpenUpload={() => setUploadOpen(true)}
        onChangeBand={handleChangeBand}
        onChangeViewMode={setViewMode}
        onChangeDimensionMode={setDimensionMode}
        onPulseSignal={() => setPulseTrigger((p) => p + 1)}
        onToggleAllDoors={handleToggleAllDoors}
      />

      <main className="flex min-h-0 flex-1 flex-col md:flex-row">
        {/* Main Canvas Stage */}
        <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden bg-zinc-50">
          {isLoadingPreset && !floorplan ? (
            <div className="flex h-full flex-col items-center justify-center gap-2.5 text-muted-foreground">
              <Loader2 className="h-6 w-6 animate-spin text-foreground" />
              <p className="text-sm">Loading floorplan...</p>
            </div>
          ) : loadError && !floorplan ? (
            <div className="flex h-full flex-col items-center justify-center gap-3 p-6 text-center">
              <div className="flex h-10 w-10 items-center justify-center rounded-full border bg-background text-destructive">
                <AlertTriangle className="h-5 w-5" />
              </div>
              <p className="text-sm font-medium">{loadError}</p>
              <button
                type="button"
                onClick={() => void handleSelectPreset(DEFAULT_PRESET_ID)}
                className="rounded-md border bg-background px-3 py-1.5 text-xs font-medium shadow-xs hover:bg-accent cursor-pointer"
              >
                Retry
              </button>
            </div>
          ) : floorplan ? (
            dimensionMode === '3d' ? (
              <RFCanvas3D
                floorplan={floorplan}
                nodes={nodes}
                baselineSim={baselineSim}
                currentSim={currentSim}
                bandGHz={bandGHz}
                viewMode={viewMode}
                pulseTrigger={pulseTrigger}
                onToggleDoor={handleToggleDoor}
                onCycleWallMaterial={handleCycleWallMaterial}
                onMoveNode={handleMoveNode}
              />
            ) : (
              <RFCanvas
                floorplan={floorplan}
                nodes={nodes}
                baselineSim={baselineSim}
                currentSim={currentSim}
                bandGHz={bandGHz}
                viewMode={viewMode}
                pulseTrigger={pulseTrigger}
                onToggleDoor={handleToggleDoor}
                onCycleWallMaterial={handleCycleWallMaterial}
                onMoveNode={handleMoveNode}
              />
            )
          ) : null}

          {loadError && floorplan && (
            <div className="pointer-events-none absolute bottom-3 left-3 z-20 rounded-md border border-destructive/30 bg-background/95 px-3 py-1.5 text-xs text-destructive shadow-sm">
              {loadError}
            </div>
          )}
        </div>

        {/* Right Control & Verification Drawer (~30% width) */}
        <ControlDrawer
          floorplan={floorplan}
          nodes={nodes}
          baselineSim={baselineSim}
          currentSim={currentSim}
          isOptimizing={isOptimizing}
          optimizeSteps={optimizeSteps}
          engineUsed={engineUsed}
          voiceLoading={voiceLoading}
          voiceResponse={voiceResponse}
          voiceError={voiceError}
          onOptimize={() => void runOptimization()}
          onCancelOptimize={handleCancelOptimize}
          onResetToOneRouter={handleResetToOneRouter}
          onSendVoiceCommand={(inp) => void handleSendVoiceCommand(inp)}
        />
      </main>

      <UploadModal
        isOpen={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onFloorplanLoaded={handleUploadedFloorplan}
      />
    </div>
  );
}
