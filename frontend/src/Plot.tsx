import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";
import type { Theme } from "./theme";

type Props = {
  data: Partial<Plotly.Data>[];
  layout?: Partial<Plotly.Layout>;
  theme: Theme;
  height?: number;
};

/** Thin wrapper around Plotly.react with the dashboard's chart chrome applied. */
export default function Plot({ data, layout = {}, theme, height = 280 }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const axis = {
      gridcolor: theme.grid,
      linecolor: theme.axis,
      zerolinecolor: theme.axis,
      tickfont: { color: theme.text2, size: 11 },
      title: { font: { color: theme.text2, size: 12 } },
      automargin: true,
    };
    const base: Partial<Plotly.Layout> = {
      height,
      margin: { l: 56, r: 16, t: 28, b: 44 },
      paper_bgcolor: theme.surface,
      plot_bgcolor: theme.surface,
      font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', color: theme.text, size: 12 },
      hovermode: "x unified",
      hoverlabel: { bgcolor: theme.surface, bordercolor: theme.axis, font: { color: theme.text } },
      legend: { orientation: "h", y: 1.12, x: 0, font: { color: theme.text2 } },
      showlegend: data.length > 1,
    };
    const merged = {
      ...base,
      ...layout,
      xaxis: { ...axis, ...(layout.xaxis || {}), title: { ...axis.title, ...((layout.xaxis as any)?.title || {}) } },
      yaxis: { ...axis, ...(layout.yaxis || {}), title: { ...axis.title, ...((layout.yaxis as any)?.title || {}) } },
    } as Partial<Plotly.Layout>;
    Plotly.react(ref.current, data as Plotly.Data[], merged, { displayModeBar: false, responsive: true });
  }, [data, layout, theme, height]);
  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);
  return <div ref={ref} style={{ width: "100%" }} />;
}
