import { useEffect, useState } from "react";
import axios from "axios";

const API = "http://localhost:8000";

function TypeBadge({ type }) {
  const cls =
    type === "STRUCTURING" ? "type-structuring" :
    type === "CYCLING"     ? "type-cycling"     : "type-fan_out";
  return <span className={`alert-type-badge ${cls}`}>{type}</span>;
}

function SevBadge({ sev }) {
  const cls = sev === "HIGH" ? "sev-high" : "sev-medium";
  return <span className={`alert-severity-badge ${cls}`}>{sev}</span>;
}

function AlertCard({ alert: a }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div
      className={`alert-card ${a.severity.toLowerCase()}`}
      onClick={() => setExpanded(e => !e)}
    >
      <div className="alert-card-top">
        <TypeBadge type={a.type} />
        <SevBadge sev={a.severity} />
        <span className="alert-conf">{(a.confidence * 100).toFixed(0)}% conf</span>
      </div>
      <div
        className="alert-desc"
        style={{
          display: expanded ? undefined : "-webkit-box",
          WebkitLineClamp: expanded ? undefined : 2,
          WebkitBoxOrient: "vertical",
          overflow: "hidden",
        }}
      >
        {a.description}
      </div>
      <div className="alert-meta">
        <span>🏦 {a.bank_hint}</span>
        {a.nodes.length > 0 && (
          <span>
            Nodes: {a.nodes.slice(0, 2).map(n => n.slice(0, 8)).join(", ")}
            {a.nodes.length > 2 ? ` +${a.nodes.length - 2}` : ""}
          </span>
        )}
        <span style={{ marginLeft: "auto", color: "var(--text-dim)" }}>
          {expanded ? "▲ less" : "▼ more"}
        </span>
      </div>
    </div>
  );
}

export function AlertList() {
  const [alerts, setAlerts] = useState([]);
  const [loading, setLoading] = useState(true);

  async function fetchAlerts() {
    try {
      const res = await axios.get(`${API}/alerts`);
      setAlerts(res.data);
    } catch { /* keep stale data */ }
    finally { setLoading(false); }
  }

  useEffect(() => {
    fetchAlerts();
    const id = setInterval(fetchAlerts, 30_000);
    return () => clearInterval(id);
  }, []);

  const highCount = alerts.filter(a => a.severity === "HIGH").length;

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-title">
          <span className="panel-title-icon">⚠</span>
          Fraud Alerts
        </span>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {highCount > 0 && (
            <span className="panel-badge red">{highCount} HIGH</span>
          )}
          <span className="panel-badge cyan">{alerts.length} TOTAL</span>
        </div>
      </div>

      <div className="panel-body">
        {loading ? (
          <div className="no-data">Loading alerts…</div>
        ) : alerts.length === 0 ? (
          <div className="no-data">No alerts detected</div>
        ) : (
          <div className="alert-scroll">
            {alerts.map(a => <AlertCard key={a.alert_id} alert={a} />)}
          </div>
        )}
      </div>
    </div>
  );
}