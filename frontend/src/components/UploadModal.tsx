import { useEffect, useRef, useState } from 'react';
import { AlertCircle, FileImage, Loader2, UploadCloud } from 'lucide-react';
import type { FloorplanGeometry, SampleFloorplanInfo } from '../types';
import { getSamples, vectorizeFloorplan } from '../api/client';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';

export interface UploadModalProps {
  isOpen: boolean;
  onClose: () => void;
  onFloorplanLoaded: (floorplan: FloorplanGeometry) => void;
}

export function UploadModal({ isOpen, onClose, onFloorplanLoaded }: UploadModalProps) {
  const [samples, setSamples] = useState<SampleFloorplanInfo[]>([]);
  const [loadingSamples, setLoadingSamples] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [isVectorizing, setIsVectorizing] = useState(false);
  const [activeLabel, setActiveLabel] = useState<string>('');
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setError(null);
    let cancelled = false;
    setLoadingSamples(true);
    getSamples()
      .then((list) => {
        if (!cancelled) setSamples(list);
      })
      .catch(() => {
        if (!cancelled) setSamples([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingSamples(false);
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen]);

  const handleFile = async (file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('Please upload a PNG or JPG floorplan image.');
      return;
    }
    setError(null);
    setIsVectorizing(true);
    setActiveLabel(file.name);
    try {
      const fp = await vectorizeFloorplan({ file });
      onFloorplanLoaded(fp);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to vectorize floorplan.');
    } finally {
      setIsVectorizing(false);
    }
  };

  const handleSampleClick = async (sample: SampleFloorplanInfo) => {
    setError(null);
    setIsVectorizing(true);
    setActiveLabel(sample.label);
    try {
      const fp = await vectorizeFloorplan({ sampleFilename: sample.filename });
      onFloorplanLoaded(fp);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to vectorize sample floorplan.');
    } finally {
      setIsVectorizing(false);
    }
  };

  return (
    <Dialog
      open={isOpen}
      onOpenChange={(open) => {
        if (!open && !isVectorizing) onClose();
      }}
    >
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Upload Floorplan</DialogTitle>
          <DialogDescription>
            Extract walls, shelter concrete, doors, and metric scale from any floorplan image.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          {isVectorizing ? (
            <div className="flex flex-col items-center justify-center rounded-lg border bg-muted/40 px-6 py-10 text-center">
              <Loader2 className="mb-3 h-6 w-6 animate-spin text-foreground" />
              <p className="text-sm font-medium">Extracting floorplan geometry...</p>
              <p className="mt-1 text-xs text-muted-foreground">{activeLabel}</p>
            </div>
          ) : (
            <>
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file) void handleFile(file);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-6 py-8 text-center transition-colors ${
                  isDragging
                    ? 'border-foreground bg-muted'
                    : 'border-border bg-muted/30 hover:border-foreground/40 hover:bg-muted/60'
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void handleFile(file);
                    e.target.value = '';
                  }}
                />
                <div className="mb-2.5 flex h-10 w-10 items-center justify-center rounded-lg border bg-background text-foreground shadow-xs">
                  <UploadCloud className="h-5 w-5" />
                </div>
                <p className="text-sm font-medium">
                  Drop a PNG or JPG here, or <span className="underline underline-offset-4">browse</span>
                </p>
                <p className="mt-1 text-xs text-muted-foreground">
                  HDB BTO brochures, condo plans, or sketches
                </p>
              </div>

              {loadingSamples ? (
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Loading sample floorplans...
                </div>
              ) : samples.length > 0 ? (
                <div className="space-y-2">
                  <p className="text-xs font-medium text-muted-foreground">Sample floorplans</p>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {samples.map((sample) => (
                      <button
                        key={sample.filename}
                        type="button"
                        onClick={() => void handleSampleClick(sample)}
                        className="flex items-center gap-3 rounded-lg border bg-background p-2 text-left transition-colors hover:bg-accent cursor-pointer"
                      >
                        <div className="h-11 w-12 shrink-0 overflow-hidden rounded-md border bg-muted">
                          <img
                            src={sample.url}
                            alt={sample.label}
                            className="h-full w-full object-cover"
                            loading="lazy"
                          />
                        </div>
                        <div className="min-w-0 flex-1">
                          <p className="truncate text-xs font-medium">{sample.label}</p>
                          <p className="mt-0.5 flex items-center gap-1 text-[11px] text-muted-foreground">
                            <FileImage className="h-3 w-3 shrink-0" />
                            <span className="truncate">{sample.filename}</span>
                          </p>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}
            </>
          )}

          {error && (
            <div className="flex items-start gap-2 rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-xs text-destructive">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
