import { pct } from "../../shared/api/client";

/** A 0–100 scale with the decision threshold drawn like a grease-pencil mark. */
export function ScoreRuler({ score, threshold }: { score: number; threshold: number }) {
  const W = 300, x0 = 10, x1 = 290;
  const X = (v: number) => x0 + (x1 - x0) * Math.min(Math.max(v, 0), 1);
  const ticks = Array.from({ length: 11 }, (_, i) => i / 10);
  const sx = X(score), tx = X(threshold);
  const labelLeft = sx > 240;

  return (
    <svg className="ruler" viewBox={`0 0 ${W} 92`} role="img"
      aria-label={`Malignant score ${pct(score)} against threshold ${pct(threshold, 0)}`}>
      <rect x={x0} y={38} width={tx - x0} height={10} rx={2} fill="var(--benign)" fillOpacity={0.28} />
      <rect x={tx} y={38} width={x1 - tx} height={10} rx={2} fill="var(--malignant)" fillOpacity={0.28} />
      {ticks.map((t) => (
        <g key={t}>
          <line x1={X(t)} x2={X(t)} y1={50} y2={t % 0.5 === 0 ? 58 : 54} stroke="var(--muted)" strokeWidth={1} />
          {(t * 10) % 5 === 0 && <text x={X(t)} y={70} textAnchor="middle" className="ruler-tick">{Math.round(t * 100)}</text>}
        </g>
      ))}
      <line x1={tx} x2={tx} y1={30} y2={58} stroke="var(--grease)" strokeWidth={2.5} strokeLinecap="round" />
      <text x={tx} y={86} textAnchor="middle" className="ruler-threshold">threshold {Math.round(threshold * 100)}</text>
      <path d={`M${sx} 36 l-6 -10 h12 z`} fill="var(--ink)" />
      <text x={sx + (labelLeft ? -9 : 9)} y={22} textAnchor={labelLeft ? "end" : "start"} className="ruler-score">{pct(score)}</text>
    </svg>
  );
}
