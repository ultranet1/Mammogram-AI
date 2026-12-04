import { useResults } from "../../shared/api/hooks";

import type { ResultTable } from "../../shared/api/client";

const COLUMN_NAMES: Record<string, string> = {
  roc_auc: "ROC-AUC", pr_auc: "PR-AUC", sensitivity: "Sensitivity", specificity: "Specificity",
  balanced_acc: "Balanced acc.", f1: "F1", pointing_game: "Pointing game", pg_chance: "Chance level",
  pixel_auc: "Pixel ROC-AUC", pixel_ap: "Pixel AP", "dice@0.5": "Dice @ 0.5", model: "Model", n: "Cases",
  threshold: "Threshold", lambda: "λ",
};
const MODEL_NAMES: Record<string, string> = {
  control_lambda0: "Control, λ = 0", selected: "ROI-guided, λ = 0.5",
  M1_image_only: "Image only", M2_metadata_only: "Metadata only", M3_image_meta: "Image + metadata", M4_roi_meta: "ROI image + metadata",
};

const fmt = (v: unknown) =>
  v === null || v === undefined ? "" : typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(3)) : typeof v === "string" ? (MODEL_NAMES[v] ?? v.replace("lambda=", "λ = ")) : String(v);

export function ResultsPage() {
  const query = useResults();
  const tables = query.data ?? null;
  const error = query.isError ? (query.error as Error).message : null;

  return (
    <div className="page">
      <header className="page-head">
        <h1>What the experiments found</h1>
        <p>
          ROI supervision moved the model’s attention towards radiologist-marked lesions, with no statistically supported change in
          classification. These tables are read from the saved files in <code>results/</code>, so they always match the experiments.
        </p>
      </header>
      {error && <div className="error" role="alert">Could not load results: {error}</div>}
      {!tables && !error && <p className="muted">Loading tables…</p>}
      {tables?.map((t) => {
        const best = bestPerColumn(t);
        return (
          <section key={t.slug} className="result-table">
            <h2>{t.title}</h2>
            <div className="table-scroll">
              <table>
                <thead><tr>{t.columns.map((c, j) => <th key={c} scope="col" className={typeof t.rows[0]?.[j] === "number" ? "num" : ""}>{COLUMN_NAMES[c] ?? c}</th>)}</tr></thead>
                <tbody>
                  {t.rows.map((r, i) => (
                    <tr key={i}>
                      {r.map((v, j) => (
                        <td key={j} className={typeof v === "number" ? `num ${best[j] === i ? "best" : ""}` : ""}>
                          {fmt(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="source">Source: <code>{t.source}</code></p>
          </section>
        );
      })}
    </div>
  );
}

/** Row index of the highest value per numeric column, for tables with 3+ rows. */
function bestPerColumn(t: ResultTable): Record<number, number> {
  const out: Record<number, number> = {};
  if (t.rows.length < 3) return out;
  t.columns.forEach((c, j) => {
    if (c === "threshold" || c === "n") return;
    let bi = -1, bv = -Infinity;
    t.rows.forEach((r, i) => { const v = r[j]; if (typeof v === "number" && v > bv) { bv = v; bi = i; } });
    if (bi >= 0) out[j] = bi;
  });
  return out;
}

