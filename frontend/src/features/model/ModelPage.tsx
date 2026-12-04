import { pct } from "../../shared/api/client";
import { useActiveModel } from "../../shared/api/hooks";

export function ModelPage() {
  const model = useActiveModel();
  const info = model.data;
  const metrics = info?.metrics ?? {};

  return (
    <div className="page narrow">
      <header className="page-head">
        <h1>How the model reads an image</h1>
        <p>A ResNet-50 whose classifier is a 1 × 1 convolution, so it produces a benign and a malignant activation map before it produces a score.</p>
      </header>

      <ol className="how">
        <li><h3>Find the breast</h3><p>An Otsu threshold and the largest connected region locate the breast. The crop is padded by 2%, made square and resized to the model's input size.</p></li>
        <li><h3>Map class evidence</h3><p>ResNet-50 features feed a 1 × 1 convolution with two output channels: one benign map and one malignant map.</p></li>
        <li><h3>Score and decide</h3><p>Each map is averaged into a logit and softmax gives the scores. The backend compares the malignant score with the active version's threshold.</p></li>
      </ol>

      <section className="formula">
        <h2>Training objective</h2>
        <p className="eq">L = L<sub>CE</sub> + λ (0.5 L<sub>BCE</sub> + 0.5 L<sub>Dice</sub>)</p>
        <p>During training only, the true-class map was pulled towards the radiologist’s ROI mask. Masks are not needed at inference.</p>
      </section>

      {model.isError && <div className="error" role="alert">Model details unavailable: {(model.error as Error).message}</div>}
      {info && (
        <dl className="spec">
          <div><dt>Active version</dt><dd>{info.name} v{info.version}{info.activated_at ? `, active since ${new Date(info.activated_at).toLocaleDateString()}` : ""}</dd></div>
          <div><dt>Architecture</dt><dd>{info.architecture}</dd></div>
          <div><dt>ROI weight λ</dt><dd>{info.roi_lambda}</dd></div>
          <div><dt>Input</dt><dd>{info.image_size} × {info.image_size} grayscale, replicated to 3 channels</dd></div>
          <div><dt>Malignant threshold</dt><dd>{info.threshold} (chosen on validation data)</dd></div>
          {"roc_auc" in metrics && <div><dt>Locked-test ROC-AUC</dt><dd>{metrics.roc_auc.toFixed(3)}{"sensitivity" in metrics ? `; sensitivity ${pct(metrics.sensitivity)}, specificity ${pct(metrics.specificity)}` : ""}</dd></div>}
          <div><dt>Training data</dt><dd>{info.trained_on}</dd></div>
          <div><dt>Checkpoint SHA-256</dt><dd className="hash">{info.checkpoint_sha256 || "not recorded"}</dd></div>
          <div><dt>Served file SHA-256</dt><dd className="hash">{info.torchscript_sha256 || "not recorded"}</dd></div>
        </dl>
      )}
      <p className="caveat">{info?.disclaimer ?? "Research demonstration only."}</p>
    </div>
  );
}
