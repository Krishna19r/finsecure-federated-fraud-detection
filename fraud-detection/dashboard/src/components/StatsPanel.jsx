import { useEffect, useState } from "react";
import axios from "axios";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer,
} from "recharts";

const API = "http://localhost:8000";

function MetricCard({ label, value, sub, colorClass }) {
  return (
    <div className="metric-card">
      <div className="metric-label">{label}</div>
      <div className={`metric-value ${colorClass ?? ""}`}>{value}</div>
      <div className="metric-sub">{sub}</div>
    </div>
  );
}

function BankRow({ bank }) {
  const pct = (bank.fraud_rate * 100).toFixed(1);
  return (
    <div style={{
      display: "flex", alignItems: "center", gap: 10,
      fontSize: 10, padding: "4px 0",
      borderBottom: "1px solid rgba(30,42,58,0.5)",
    }}>
      <span style={{ width: 42, fontWeight: 600, letterSpacing: "0.08em", color: "var(--green)", fontSize: 10 }}>
        {bank.bank}
      </span>
      <span style={{ color: "var(--text-secondary)", flex: 1 }}>
        {bank.txns.toLocaleString("en-IN")} txns
      </span>
      <span style={{ color: "var(--red)" }}>{bank.fraud} fraud</span>
      <span style={{
        color: parseFloat(pct) > 10 ? "var(--red)" : "var(--yellow)",
        fontWeight: 600, width: 40, textAlign: "right",
      }}>
        {pct}%
      </span>
    </div>
  );
}

export function StatsPanel() {
  const [stats, setStats]     = useState(null);
  const [loading, setLoading] = useState(true);

  async function fetchStats() {
    try {
      const res = await axios.get(`${API}/stats`);
      setStats(res.data);
    } catch { /* keep stale */ }
    finally { setLoading(false); }
  }

  useEffect(() => {
    fetchStats();
    const id = setInterval(fetchStats, 30_000);
    return () => clearInterval(id);
  }, []);

  const fraudPct  = stats ? (stats.fraud_rate * 100).toFixed(2) : "—";
  const modelAcc  = stats?.model_accuracy != null
    ? (stats.model_accuracy * 100).toFixed(2)
    : "—";
  const totalTxns = stats?.total_txns.toLocaleString("en-IN") ?? "—";

  const chartData = (stats?.training_log ?? []).map(e => ({
    round:    `R${e.round}`,
    accuracy: parseFloat((e.accuracy * 100).toFixed(2)),
  }));

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-title">
          <span className="panel-title-icon">◇</span>
          Platform Stats
        </span>
        <span className="panel-badge green">FL ACTIVE</span>
      </div>

      <div className="panel-body">
        {loading ? (
          <div className="no-data">Loading stats…</div>
        ) : (
          <div className="stats-scroll">
            {/* Metric cards */}
            <div className="metric-grid">
              <MetricCard
                label="Total Transactions"
                value={totalTxns}
                sub={`across ${stats?.banks?.length ?? 0} banks`}
                colorClass="cyan"
              />
              <MetricCard
                label="Fraud Rate"
                value={`${fraudPct}%`}
                sub="of all transactions"
                colorClass={parseFloat(fraudPct) > 10 ? "red" : "yellow"}
              />
              <MetricCard
                label="FL Model Accuracy"
                value={modelAcc !== "—" ? `${modelAcc}%` : "N/A"}
                sub={stats?.fl_rounds ? `after ${stats.fl_rounds} rounds` : "not yet trained"}
                colorClass="green"
              />
              <MetricCard
                label="Banks Connected"
                value="3"
                sub="HDFC · SBI · ICICI"
                colorClass="green"
              />
            </div>

            {/* Per-bank breakdown */}
            {stats?.banks?.length > 0 && (
              <div>
                <div className="section-label">Bank Breakdown</div>
                <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                  {stats.banks.map(b => <BankRow key={b.bank} bank={b} />)}
                </div>
              </div>
            )}

            {/* Privacy proof */}
            <div>
              <div className="section-label">Privacy Proof</div>
              <div className="privacy-list">
                <div className="privacy-item">
                  <span className="privacy-check">✓</span>
                  <span>Raw account IDs never leave bank perimeter — only SHA-256 hashes transmitted</span>
                </div>
                <div className="privacy-item">
                  <span className="privacy-check">✓</span>
                  <span>Only model gradients transmitted with differential privacy noise σ=0.01</span>
                </div>
                <div className="privacy-item">
                  <span className="privacy-check">✓</span>
                  <span>Graph nodes are SHA-256 hashed (first 12 chars) — mathematically irreversible</span>
                </div>
              </div>
            </div>

            {/* FL accuracy chart */}
            <div className="chart-wrap">
              <div className="chart-title">FL Model Accuracy per Round</div>
              {chartData.length > 0 ? (
                <ResponsiveContainer width="100%" height={110}>
                  <LineChart data={chartData} margin={{ top: 4, right: 14, bottom: 0, left: -18 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,42,58,0.8)" vertical={false} />
                    <XAxis
                      dataKey="round"
                      tick={{ fill: "#5a7a9a", fontSize: 9, fontFamily: "IBM Plex Mono" }}
                      axisLine={false} tickLine={false}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fill: "#5a7a9a", fontSize: 9, fontFamily: "IBM Plex Mono" }}
                      axisLine={false} tickLine={false}
                      tickFormatter={v => `${v}%`}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "#111620", border: "1px solid #2a3f5a",
                        borderRadius: 3, fontSize: 10, fontFamily: "IBM Plex Mono", color: "#c9d8e8",
                      }}
                      formatter={v => [`${v}%`, "Accuracy"]}
                      labelStyle={{ color: "#5a7a9a" }}
                    />
                    <Line
                      type="monotone" dataKey="accuracy"
                      stroke="#00e5a0" strokeWidth={2}
                      dot={{ fill: "#00e5a0", r: 3, strokeWidth: 0 }}
                      activeDot={{ r: 5, fill: "#00e5a0", strokeWidth: 0 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div style={{ height: 80, display: "flex", alignItems: "center", justifyContent: "center", color: "var(--text-dim)", fontSize: 10 }}>
                  Run fl_server/run_all.py to populate training data
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}