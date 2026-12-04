import { Link } from "react-router-dom";
import { pct, type Reading } from "../../shared/api/client";
import { ScoreRuler } from "./ScoreRuler";

const STEPS = ["Grayscale", "Breast crop (Otsu + largest region)", "Square padding", "Resize to 512 × 512", "ImageNet normalisation", "ROI-guided ResNet-50"];

export function ReadingPanel({ reading: r, onDelete }: { reading: Reading | null; onDelete?: () => void }) {
  if (!r) {
    return (
      <div className="reading idle">
        <h2>Model reading</h2>
        <p>Upload an image to see the malignant-class score, the decision against the validation-selected threshold, and where the model looked.</p>
        <ol className="steps">{STEPS.map((s) => <li key={s}>{s}</li>)}</ol>
      </div>
    );
  }
  const malignant = r.label === "malignant";
  const near = Math.abs(r.margin) < 0.05;

  const download = () => {
    const { images: _images, ...report } = r;
    const blob = new Blob([JSON.stringify({ ...report, note: "Research output, not a diagnosis" }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${(r.study_label || r.id || "reading").replace(/[^\w-]+/g, "_")}-reading.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  return (
    <div className="reading">
      <div className={`verdict ${r.label}`}>
        <span className="verdict-kicker">Research classification</span>
        <span className="verdict-label">{malignant ? "Malignant class" : "Benign class"}</span>
        <span className="verdict-why">
          Malignant score {pct(r.malignant_score)} is {malignant ? "at or above" : "below"} the {pct(r.threshold, 0)} threshold
          {near ? ", within 5 points of it, so treat this reading as borderline." : "."}
        </span>
      </div>

      <ScoreRuler score={r.malignant_score} threshold={r.threshold} />

      <dl className="facts">
        <div><dt>Malignant score</dt><dd>{pct(r.malignant_score)}</dd></div>
        <div><dt>Benign score</dt><dd>{pct(r.benign_score)}</dd></div>
        <div><dt>Distance from threshold</dt><dd>{r.margin >= 0 ? "+" : "−"}{(Math.abs(r.margin) * 100).toFixed(1)} pts</dd></div>
        <div><dt>Model</dt><dd>{r.model_version.name} v{r.model_version.version}, λ {r.model_version.roi_lambda}</dd></div>
        <div className="wide"><dt>Input</dt><dd>{r.source_format.toUpperCase()}, {r.bit_depth}-bit, {r.original_size[0]} × {r.original_size[1]}</dd></div>
      </dl>

      {r.notes.length > 0 && <ul className="notes">{r.notes.map((n) => <li key={n}>{n}</li>)}</ul>}

      <div className="timings">
        <h3>Processing time</h3>
        <TimingBar timings={r.timings_ms} />
      </div>

      {r.stored ? (
        <p className="saved">
          Saved to <Link to={`/studies/${r.id}`}>your studies</Link>
          {r.retain_until ? ` until ${new Date(r.retain_until).toLocaleDateString()}` : ""}.
        </p>
      ) : (
        <p className="saved muted">Not stored: this reading disappears when you leave the page.</p>
      )}

      <p className="caveat">
        Scores are softmax outputs of a research model, not calibrated probabilities of cancer. A benign-class reading does not rule out cancer.
      </p>

      <div className="actions">
        <button className="ghost wide" onClick={download}>Download reading (JSON)</button>
        {onDelete && <button className="ghost wide danger" onClick={onDelete}>Delete study</button>}
      </div>
    </div>
  );
}

function TimingBar({ timings }: { timings: Record<string, number> }) {
  const entries = Object.entries(timings);
  const total = entries.reduce((a, [, v]) => a + v, 0) || 1;
  return (
    <div>
      <div className="tbar" role="img" aria-label={entries.map(([k, v]) => `${k} ${v} ms`).join(", ")}>
        {entries.map(([k, v]) => <span key={k} className={`tseg ${k}`} style={{ flexGrow: v / total }} />)}
      </div>
      <ul className="tlegend">
        {entries.map(([k, v]) => <li key={k}><span className={`tkey ${k}`} />{k} <b>{Math.round(v)} ms</b></li>)}
      </ul>
    </div>
  );
}
