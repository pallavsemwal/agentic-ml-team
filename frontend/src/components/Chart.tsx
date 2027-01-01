import { type PointerEvent, useEffect, useMemo, useRef, useState } from "react";
import { day, number } from "../format";
import type { ChartData, ChartRow } from "../types";
import { look } from "./ui";

const ROW = 26;
const TOP = 26;
const BOTTOM = 40;

/** Draws the charts of `charts.py`. Each has a table beside it, so no number is here alone. */
export function Chart({ data }: { data: ChartData }) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  const [tip, setTip] = useState<{ x: number; y: number; row: ChartRow } | null>(null);

  useEffect(() => {
    if (!box.current || typeof ResizeObserver === "undefined") return;
    const watched = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.max(280, entry.contentRect.width));
    });
    watched.observe(box.current);
    return () => watched.disconnect();
  }, []);

  const show = (row: ChartRow) => (event: PointerEvent) => {
    const at = box.current?.getBoundingClientRect();
    if (at) setTip({ x: event.clientX - at.left, y: event.clientY - at.top, row });
  };
  const hide = () => setTip(null);
  const who = [...new Set(data.rows.map((row) => row.who))];
  const legend = data.kind === "dots" && who.length > 1;
  const Drawn = data.kind === "steps" ? Steps : Rows;
  return (
    <figure className="chart" ref={box}>
      {legend && (
        <ul className="legend">
          {who.map((name) => (
            <li key={name}>
              <i className={`dot ${seriesOf(name)}`} /> {name}
            </li>
          ))}
        </ul>
      )}
      <Drawn data={data} width={width} show={show} hide={hide} />
      {tip && (
        <div
          className="tip"
          style={{ left: Math.min(tip.x + 12, width - 190), top: tip.y + 12 }}
          role="status"
        >
          <strong>{tip.row.label}</strong>
          {tipLines(tip.row).map((line) => (
            <span key={line}>{line}</span>
          ))}
        </div>
      )}
    </figure>
  );
}

function tipLines(row: ChartRow): string[] {
  const lines: string[] = [];
  if (row.value !== undefined) {
    const error = row.se === undefined ? "" : ` ± ${number(row.se, 5)}`;
    lines.push(`${row.who ?? "Value"}: ${number(row.value, 5)}${error}`);
  }
  if (row.rate !== undefined) lines.push(`Error rate: ${percent(row.rate)}`);
  if (row.elsewhere != null) lines.push(`All other rows: ${percent(row.elsewhere)}`);
  if (row.rows !== undefined) lines.push(`Rows: ${row.rows.toLocaleString("en")}`);
  if (row.at) lines.push(`Since ${day(row.at)}`);
  return lines;
}

const percent = (value: number) => `${(100 * value).toFixed(1)}%`;

function seriesOf(who: string | undefined): string {
  if (who === "Champion") return "series-1";
  if (who === "Candidate") return "series-2";
  return who === undefined ? "series-1" : `fill-${look(who.replaceAll("_", " ")).tone}`;
}

type Drawing = {
  data: ChartData;
  width: number;
  show: (row: ChartRow) => (event: PointerEvent) => void;
  hide: () => void;
};

/** Round values that cover the numbers, and where each is along `length`. */
export function scale(values: number[], length: number, zero = false) {
  let low = Math.min(...values, ...(zero ? [0] : []));
  let high = Math.max(...values, ...(zero ? [0] : []));
  if (low === high) [low, high] = [low - Math.abs(low || 1) * 0.1, high + Math.abs(high || 1) * 0.1];
  const rough = (high - low) / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((one) => one * power).find((one) => one >= rough) ?? rough;
  const first = Math.floor(low / step + 1e-9);
  const last = Math.ceil(high / step - 1e-9);
  const ticks = Array.from({ length: last - first + 1 }, (_, at) => (first + at) * step);
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const at = (value: number) => ((value / step - first) / (last - first)) * length;
  return { ticks, at, text: (value: number) => (Math.abs(value) < step / 1e6 ? 0 : value).toFixed(digits) };
}

/** One line for each label, and the values along it. */
function Rows({ data, width, show, hide }: Drawing) {
  const labels = useMemo(() => [...new Set(data.rows.map((row) => row.label))], [data]);
  const bars = data.kind === "bars";
  const left = Math.min(width * 0.42, 12 + 6.6 * Math.max(...labels.map((label) => label.length)));
  const plot = width - left - 20;
  const height = TOP + labels.length * ROW + BOTTOM;
  const values = [
    ...data.rows.flatMap((row) => [row.value ?? row.rate ?? 0, row.low, row.high]),
    ...data.lines.map((line) => line.at),
  ].filter((value) => value !== undefined);
  const x = scale(values, plot, bars);
  const middle = (label: string) => TOP + labels.indexOf(label) * ROW + ROW / 2;
  const most = Math.floor((left - 12) / 6.4);
  return (
    <svg width={width} height={height} role="img" aria-label={`${data.title}. ${data.rows.length} values, also in the table.`}>
      {x.ticks.map((tick) => (
        <g key={tick}>
          <line className="grid" x1={left + x.at(tick)} x2={left + x.at(tick)} y1={TOP} y2={height - BOTTOM} />
          <text x={left + x.at(tick)} y={height - BOTTOM + 15} textAnchor="middle">
            {bars ? percent(tick) : x.text(tick)}
          </text>
        </g>
      ))}
      <text className="axis-name" x={left + plot / 2} y={height - 6} textAnchor="middle">
        {data.title}
      </text>
      {labels.map((label) => (
        <text key={label} className="row-name" x={left - 10} y={middle(label) + 4} textAnchor="end">
          <title>{label}</title>
          {label.length > most ? `${label.slice(0, most - 1)}…` : label}
        </text>
      ))}
      {bars &&
        data.rows.map((row) => (
          <path
            key={row.label}
            className="series-1"
            d={barPath(left, middle(row.label) - 7, x.at(row.rate ?? 0), 14)}
            onPointerMove={show(row)}
            onPointerLeave={hide}
          />
        ))}
      {data.lines.map((line) => {
        const at = left + x.at(line.at);
        const near = at > width - 110;
        return (
          <g key={`${line.at}${line.name ?? ""}`}>
            <line className={line.name ? "mark-line" : "zero-line"} x1={at} x2={at} y1={TOP - 6} y2={height - BOTTOM} />
            {line.name && (
              <text x={near ? at + 4 : at} y={TOP - 11} textAnchor={near ? "end" : "middle"}>
                {line.name}
              </text>
            )}
          </g>
        );
      })}
      {data.spans.map((span) => (
        <line
          key={span.label}
          className="span"
          x1={left + x.at(span.low)}
          x2={left + x.at(span.high)}
          y1={middle(span.label)}
          y2={middle(span.label)}
        />
      ))}
      {!bars &&
        data.rows.map((row) => {
          const at = left + x.at(row.value ?? 0);
          const y = middle(row.label);
          return (
            <g key={`${row.label}${row.who}`} onPointerMove={show(row)} onPointerLeave={hide}>
              {row.low !== undefined && row.high !== undefined && (
                <line className="error-bar" x1={left + x.at(row.low)} x2={left + x.at(row.high)} y1={y} y2={y} />
              )}
              <circle className={`marker ${seriesOf(row.who)}`} cx={at} cy={y} r={5} />
              <rect x={at - 12} y={y - 12} width={24} height={24} fill="transparent" />
            </g>
          );
        })}
    </svg>
  );
}

function barPath(x: number, y: number, length: number, thick: number): string {
  const r = Math.min(4, length);
  return `M${x} ${y}h${length - r}q${r} 0 ${r} ${r}v${thick - 2 * r}q0 ${r} ${-r} ${r}h${r - length}z`;
}

/** A value that holds until the next one: each champion's score from when it became it. */
function Steps({ data, width, show, hide }: Drawing) {
  const left = 64;
  const height = 240;
  const rows = data.rows;
  const times = rows.map((row) => Date.parse(row.at ?? ""));
  const first = Math.min(...times);
  const spread = Math.max(...times) - first || 1;
  const plot = width - left - 90;
  const x = (at: number) => left + 20 + ((at - first) / spread) * plot;
  const tall = height - TOP - BOTTOM;
  const y = scale(rows.flatMap((row) => [row.low ?? 0, row.high ?? 0]), tall);
  const up = (value: number) => TOP + tall - y.at(value);
  const path = rows
    .map((row, at) => {
      const end = times[at + 1];
      const here = `${x(times[at] ?? 0)} ${up(row.value ?? 0)}`;
      return `${at ? "L" : "M"}${here}H${end === undefined ? width - 20 : x(end)}`;
    })
    .join("");
  return (
    <svg width={width} height={height} role="img" aria-label={`${data.title}, over time. Also in the table.`}>
      {y.ticks.map((tick) => (
        <g key={tick}>
          <line className="grid" x1={left} x2={width - 10} y1={up(tick)} y2={up(tick)} />
          <text x={left - 8} y={up(tick) + 4} textAnchor="end">
            {y.text(tick)}
          </text>
        </g>
      ))}
      <text className="axis-name" x={left} y={12}>
        {data.title}
      </text>
      <path className="line-1" d={path} />
      {rows.map((row, at) => (
        <g key={row.label} onPointerMove={show(row)} onPointerLeave={hide}>
          <line className="error-bar" x1={x(times[at] ?? 0)} x2={x(times[at] ?? 0)} y1={up(row.low ?? 0)} y2={up(row.high ?? 0)} />
          <circle className="marker series-1" cx={x(times[at] ?? 0)} cy={up(row.value ?? 0)} r={5} />
          <rect x={x(times[at] ?? 0) - 12} y={up(row.value ?? 0) - 12} width={24} height={24} fill="transparent" />
          <text x={x(times[at] ?? 0)} y={height - 20} textAnchor="middle">
            {row.label.replace("Champion ", "#")}
          </text>
        </g>
      ))}
    </svg>
  );
}
