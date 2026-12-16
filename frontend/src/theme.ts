// Chart palette (validated reference palette: fixed categorical order, reserved status colours)
import { useEffect, useState } from "react";

export type Theme = {
  mode: "light" | "dark";
  surface: string;
  text: string;
  text2: string;
  grid: string;
  axis: string;
  series: string[];
  status: Record<"healthy" | "watch" | "warning" | "critical", string>;
};

const STATUS = { healthy: "#0aac23", watch: "#fbb315", warning: "#f18a59", critical: "#dc3c3d" };

export const LIGHT: Theme = {
  mode: "light",
  surface: "#ffffff",
  text: "#191919",
  text2: "#666666",
  grid: "#e7e7e7",
  axis: "#c2c2c2",
  series: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  status: STATUS,
};

export const DARK: Theme = {
  mode: "dark",
  surface: "#191919",
  text: "#efefef",
  text2: "#9c9c9c",
  grid: "#303030",
  axis: "#474747",
  series: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
  status: STATUS,
};

export function useTheme(): Theme {
  const q = window.matchMedia("(prefers-color-scheme: dark)");
  const [dark, setDark] = useState(q.matches);
  useEffect(() => {
    const h = (e: MediaQueryListEvent) => setDark(e.matches);
    q.addEventListener("change", h);
    return () => q.removeEventListener("change", h);
  }, [q]);
  return dark ? DARK : LIGHT;
}

export const LEVEL_LABEL: Record<string, string> = {
  healthy: "Healthy",
  watch: "Watch",
  warning: "Warning",
  critical: "Critical",
};
export const LEVEL_ICON: Record<string, string> = { healthy: "✓", watch: "◔", warning: "▲", critical: "✕" };
