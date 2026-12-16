import { useEffect, useState } from "react";
import { api } from "./api";
import BearingView from "./BearingView";
import EngineView from "./EngineView";
import ModelsView from "./ModelsView";
import { useTheme } from "./theme";

const TABS = [
  { id: "engines", label: "Engine health & RUL" },
  { id: "bearings", label: "Bearing monitoring" },
  { id: "models", label: "Model performance & XAI" },
] as const;

export default function App() {
  const theme = useTheme();
  const [tab, setTab] = useState<(typeof TABS)[number]["id"]>("engines");
  const [metrics, setMetrics] = useState<any>();
  useEffect(() => { api.metrics().then(setMetrics).catch(() => {}); }, []);

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <span className="logo" aria-hidden>◎</span>
          <div>
            <h1>Predictive Maintenance</h1>
            <span className="muted">Remaining useful life · failure risk · explainable AI</span>
          </div>
        </div>
        <nav className="tabs" role="tablist">
          {TABS.map((t) => (
            <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? "on" : ""} onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      {tab === "engines" && <EngineView theme={theme} />}
      {tab === "bearings" && <BearingView theme={theme} metrics={metrics} />}
      {tab === "models" && <ModelsView theme={theme} m={metrics} />}
    </div>
  );
}
