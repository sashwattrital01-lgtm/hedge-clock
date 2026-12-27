import { useState } from "react";
import { fmt, type Context } from "./api";

import { ChevronLeft, ChevronRight } from "lucide-react";
export default function Experience({ run }: Context) {
  const rows = run.rows;
  const [i, seek] = useState(0);
  const d = rows[i];
  if (!d) return null;
  const pnl =
    Number(d["RL MTM P&L (USD)"]) - Number(d["Baseline MTM P&L (USD)"]);
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">Hedge replay</div>
          <h2>
            {d.Date} · {String(d.Action).replaceAll("_", " ")}
          </h2>
        </div>
        <div className="actions">
          <button
            className="icon"
            aria-label="Previous step"
            disabled={i === 0}
            onClick={() => seek(i - 1)}
          >
            <ChevronLeft />
          </button>
          <span className="sm">
            {i + 1} / {rows.length}
          </span>
          <button
            aria-label="Next step"
            className="icon"
            disabled={i === rows.length - 1}
            onClick={() => seek(i + 1)}
          >
            <ChevronRight />
          </button>
        </div>
      </div>
      <input
        type="range"
        aria-label="Hedge step"
        min={0}
        max={rows.length - 1}
        value={i}
        style={{
          backgroundSize: (i / (rows.length - 1 || 1)) * 100 + "% 100%",
        }}
        onChange={(e) => seek(+e.target.value)}
      />
      <div className="inspect">
        {Object.entries({
          "Delta target": fmt(d["GK Delta (%)"]) + "%",
          "Learned hedge": fmt(d["RL Hedge (%)"]) + "%",
          "Trade in EUR": fmt(d["Trade (EUR)"]),
          "Costs in USD": fmt(d["Tx Cost (USD)"]),
          "P&L vs reference (USD)": (pnl > 0 ? "+" : "") + fmt(pnl, 2),
        }).map(([label, value]) => (
          <div key={label}>
            <small>{label}</small>
            <b>{value}</b>
          </div>
        ))}
      </div>
      <p className="hint">
        Drag through the selected path to follow each hedge adjustment. P&L
        includes trading and funding costs.
      </p>
    </section>
  );
}
