import { useEffect, useRef, useState } from "react";

const MAX_ROWS = 20;
const WS_URL   = "ws://localhost:8000/ws/feed";

function fmtTime(ts) {
  try {
    return new Date(ts).toLocaleTimeString("en-IN", { hour12: false });
  } catch {
    return ts.slice(11, 19) || "—";
  }
}

function riskColor(score) {
  if (score > 0.7) return "var(--red)";
  if (score > 0.4) return "var(--yellow)";
  return "var(--green)";
}

let _key = 0;

export function LiveFeed() {
  const [rows, setRows]           = useState([]);
  const [connected, setConnected] = useState(false);
  const [blockCount, setBlockCount] = useState(0);
  const wsRef = useRef(null);

  useEffect(() => {
    let alive = true;

    function connect() {
      if (!alive) return;
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen  = () => { if (alive) setConnected(true); };
      ws.onclose = () => {
        if (alive) {
          setConnected(false);
          setTimeout(connect, 3000);
        }
      };
      ws.onerror = () => ws.close();

      ws.onmessage = (evt) => {
        if (!alive) return;
        try {
          const row = { ...JSON.parse(evt.data), _key: _key++ };
          setRows(prev => [row, ...prev].slice(0, MAX_ROWS));
          if (row.recommendation === "BLOCK") setBlockCount(c => c + 1);
        } catch { /* ignore malformed */ }
      };
    }

    connect();
    return () => {
      alive = false;
      wsRef.current?.close();
    };
  }, []);

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-title">
          <span className="panel-title-icon">◈</span>
          Live Transaction Feed
        </span>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {blockCount > 0 && (
            <span className="panel-badge red">{blockCount} BLOCKED</span>
          )}
          <span title={connected ? "Connected" : "Reconnecting…"}>
            <span className={`ws-dot${connected ? "" : " disconnected"}`} />
          </span>
        </div>
      </div>

      <div className="panel-body">
        <div className="feed-table-wrap">
          <table className="feed-table">
            <thead>
              <tr>
                <th style={{ width: 66 }}>TIME</th>
                <th style={{ width: 50 }}>BANK</th>
                <th style={{ width: 90 }}>SENDER</th>
                <th style={{ width: 90 }}>RECEIVER</th>
                <th style={{ width: 82 }}>AMOUNT ₹</th>
                <th style={{ width: 80 }}>RISK</th>
                <th style={{ width: 68 }}>ACTION</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(row => (
                <tr
                  key={row._key}
                  className={
                    row.recommendation === "BLOCK"  ? "row-block"  :
                    row.recommendation === "REVIEW" ? "row-review" : "row-allow"
                  }
                >
                  <td className="time-cell">{fmtTime(row.timestamp)}</td>
                  <td className="bank-cell">{row.bank}</td>
                  <td className="hash-cell">{row.sender_hash.slice(0, 8)}</td>
                  <td className="hash-cell">{row.receiver_hash.slice(0, 8)}</td>
                  <td className="amount-cell">{row.amount.toLocaleString("en-IN")}</td>
                  <td>
                    <div className="risk-bar-wrap">
                      <div className="risk-bar">
                        <div
                          className="risk-bar-fill"
                          style={{
                            width: `${row.risk_score * 100}%`,
                            background: riskColor(row.risk_score),
                          }}
                        />
                      </div>
                      <span style={{ fontSize: 9, color: riskColor(row.risk_score), width: 28, textAlign: "right" }}>
                        {(row.risk_score * 100).toFixed(0)}%
                      </span>
                    </div>
                  </td>
                  <td>
                    <span className={`rec-badge rec-${row.recommendation.toLowerCase()}`}>
                      {row.recommendation}
                    </span>
                  </td>
                </tr>
              ))}
              {rows.length === 0 && (
                <tr>
                  <td colSpan={7} style={{ textAlign: "center", padding: "30px 0", color: "var(--text-dim)" }}>
                    {connected ? "Waiting for feed…" : "Connecting to feed…"}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}