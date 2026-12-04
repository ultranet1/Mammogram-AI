import { useState, type DragEvent } from "react";
import type { Reading } from "../../shared/api/client";
export interface Pending { name: string; previewUrl: string | null }

type Layer = "original" | "input" | "attention";
type CamClass = "decision" | "benign" | "malignant";

interface Props {
  prediction: Reading | null;
  pending: Pending | null;
  ready: boolean;
  onFile: (f: File) => void;
  onBrowse: () => void;
}

export function Lightbox({ prediction, pending, ready, onFile, onBrowse }: Props) {
  const [layer, setLayer] = useState<Layer>("attention");
  const [camClass, setCamClass] = useState<CamClass>("decision");
  const [opacity, setOpacity] = useState(0.7);
  const [dragging, setDragging] = useState(false);

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f && ready && !pending) onFile(f);
  };

  const camKey = camClass === "decision" ? (prediction?.label ?? "malignant") : camClass;
  const camSrc = prediction ? (camKey === "malignant" ? prediction.images.malignant_cam : prediction.images.benign_cam) : "";

  return (
    <div className="lightbox-wrap">
      {!prediction && <div className="viewer-controls-placeholder" aria-hidden="true" />}
      {prediction && (
      <div className="viewer-controls">
        <div className="segmented" role="radiogroup" aria-label="Layer">
          {([["original", "Original"], ["input", "Model input"], ["attention", "Attention map"]] as const).map(([id, label]) => (
            <button key={id} role="radio" aria-checked={layer === id} disabled={!prediction} onClick={() => setLayer(id)}>{label}</button>
          ))}
        </div>
        {layer === "attention" && (
          <div className="cam-controls">
            <div className="segmented small" role="radiogroup" aria-label="Class map">
              {([["decision", "Decision"], ["benign", "Benign"], ["malignant", "Malignant"]] as const).map(([id, label]) => (
                <button key={id} role="radio" aria-checked={camClass === id} disabled={!prediction} onClick={() => setCamClass(id)}>{label}</button>
              ))}
            </div>
            <label className="opacity">
              <span>Opacity</span>
              <input type="range" min={0} max={1} step={0.05} value={opacity} disabled={!prediction}
                onChange={(e) => setOpacity(Number(e.target.value))} />
            </label>
          </div>
        )}
      </div>
      )}

      <div
        className={`lightbox ${prediction || pending ? "lit" : ""} ${dragging ? "dragging" : ""}`}
        onDragOver={(e) => { e.preventDefault(); if (ready) setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        {pending ? (
          <div className="film scanning" aria-live="polite">
            {pending.previewUrl ? <img src={pending.previewUrl} alt="" /> : <div className="film-blank" />}
            <div className="scanline" aria-hidden="true" />
            <p className="film-caption">Reading {pending.name}</p>
          </div>
        ) : prediction ? (
          <figure className="film">
            {layer === "original" && (
              <div className="stack">
                <img src={prediction.images.original} alt="Uploaded mammogram" />
                <BBox prediction={prediction} />
              </div>
            )}
            {layer === "input" && (
              <div className="stack square">
                <img src={prediction.images.processed} alt="Cropped, padded 512 by 512 model input" />
              </div>
            )}
            {layer === "attention" && (
              <div className="stack square">
                <img src={prediction.images.processed} alt="Model input" />
                <img className="cam" src={camSrc} alt={`${camKey} class activation map`} style={{ opacity }} />
              </div>
            )}
            <figcaption>{caption(layer, camKey, prediction)}</figcaption>
          </figure>
        ) : (
          <div className="empty">
            <svg width="64" height="64" viewBox="0 0 64 64" aria-hidden="true">
              <rect x="10" y="6" width="44" height="52" rx="4" fill="none" stroke="currentColor" strokeWidth="2" strokeDasharray="5 5" />
              <path d="M32 40V22M24 29l8-8 8 8" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <p className="empty-title">{ready ? "Drop a mammogram on the lightbox" : "Waiting for the model to load"}</p>
            <p className="empty-sub">The breast region is cropped automatically. No ROI mask is needed.</p>
            <button className="ghost" onClick={onBrowse} disabled={!ready}>Choose a file</button>
          </div>
        )}
      </div>

      {prediction && layer === "attention" && (
        <div className="legend" aria-hidden="true">
          <span>Low</span><span className="ramp" /><span>High activation</span>
          <span className="legend-note">Where the model responds, not a lesion outline.</span>
        </div>
      )}
    </div>
  );
}

function caption(layer: Layer, camKey: string, p: Reading) {
  if (layer === "original") return `As uploaded, ${p.original_size[0]} × ${p.original_size[1]} px. Dashed box: the breast crop sent to the model.`;
  if (layer === "input") return "Cropped to the breast, padded square, resized to 512 × 512.";
  return `${camKey === "malignant" ? "Malignant" : "Benign"}-class activation map over the model input.`;
}

function BBox({ prediction }: { prediction: Reading }) {
  const [w, h] = prediction.original_size;
  const [l, t, r, b] = prediction.bbox;
  return (
    <svg className="bbox" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden="true">
      <rect x={l} y={t} width={r - l} height={b - t} fill="none" stroke="var(--grease)" strokeWidth={Math.max(w, h) / 300}
        strokeDasharray={`${Math.max(w, h) / 70} ${Math.max(w, h) / 110}`} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
