import { useCallback, useEffect, useRef, useState } from "react";
import axios from "axios";
import Graph from "graphology";
import Sigma from "sigma";
import { circular } from "graphology-layout";
import forceAtlas2 from "graphology-layout-forceatlas2";

const API = "http://localhost:8000";

function nodeColor(risk) {
  if (risk > 0.7) return "#ff3b5c";
  if (risk > 0.4) return "#ff7b2e";
  return "#00e5a0";
}

function nodeSize(txnCount, max) {
  const norm = max > 0 ? txnCount / max : 0;
  return 3 + norm * 12;
}

export function TransactionGraph() {
  const containerRef = useRef(null);
  const sigmaRef     = useRef(null);
  const nodeDataRef  = useRef(new Map());
  const [tooltip, setTooltip] = useState(null);
  const [status, setStatus]   = useState("loading");
  const [errMsg, setErrMsg]   = useState("");
  const [counts, setCounts]   = useState({ nodes: 0, edges: 0 });

  const buildGraph = useCallback((data) => {
    if (!containerRef.current) return;

    // Kill any previous Sigma instance cleanly
    if (sigmaRef.current) {
      try { sigmaRef.current.kill(); } catch (_) {}
      sigmaRef.current = null;
    }

    // ── Build graphology graph ──────────────────────────────────────
    const g = new Graph({ multi: false, type: "directed" });

    // Guard: safe max — never spread empty array into Math.max
    const txnCounts = data.nodes.map(n => n.txn_count ?? 0);
    const maxTxn    = txnCounts.length > 0 ? Math.max(...txnCounts) : 1;

    nodeDataRef.current.clear();

    data.nodes.forEach(n => {
      if (g.hasNode(n.id)) return;
      g.addNode(n.id, {
        label: n.id.slice(0, 8),
        size:  nodeSize(n.txn_count ?? 0, maxTxn),
        color: nodeColor(n.risk ?? 0),
        x:     Math.random(),
        y:     Math.random(),
      });
      nodeDataRef.current.set(n.id, n);
    });

    const amounts = data.edges.map(e => e.amount ?? 0);
    const maxAmt  = amounts.length > 0 ? Math.max(...amounts) : 1;

    data.edges.forEach(e => {
      if (
        !g.hasNode(e.source) ||
        !g.hasNode(e.target) ||
        e.source === e.target ||
        g.hasEdge(e.source, e.target)
      ) return;
      g.addEdge(e.source, e.target, {
        size:  1 + ((e.amount ?? 0) / maxAmt) * 3,
        color: "rgba(42,63,90,0.6)",
      });
    });

    setCounts({ nodes: g.order, edges: g.size });

    // ── Layout ──────────────────────────────────────────────────────
    circular.assign(g);
    if (g.order > 1) {
      forceAtlas2.assign(g, {
        iterations: 100,
        settings: {
          gravity:           1,
          scalingRatio:      4,
          barnesHutOptimize: true,
          barnesHutTheta:    0.7,
        },
      });
    }

    // ── Sigma renderer ──────────────────────────────────────────────
    const sigma = new Sigma(g, containerRef.current, {
      renderLabels:     false,
      defaultEdgeColor: "rgba(42,63,90,0.5)",
      defaultNodeColor: "#00e5a0",
      labelFont:        "IBM Plex Mono",
      labelSize:        9,
      labelColor:       { color: "#5a7a9a" },
    });
    sigmaRef.current = sigma;

    // ── Hover tooltip ───────────────────────────────────────────────
    // Sigma v3: the second arg is the original MouseEvent, not a
    // Sigma-patched object — use clientX/clientY, not x/y.
    sigma.on("enterNode", ({ node, event }) => {
      const nd = nodeDataRef.current.get(node);
      if (!nd || !containerRef.current) return;

      // event may be a MouseEvent (clientX/Y) or a Sigma event with x/y
      const rect = containerRef.current.getBoundingClientRect();
      const ex = event.clientX ?? event.x ?? 0;
      const ey = event.clientY ?? event.y ?? 0;

      setTooltip({ x: ex - rect.left, y: ey - rect.top, node: nd });
    });

    sigma.on("leaveNode", () => setTooltip(null));
    sigma.on("moveBody",  () => setTooltip(null));
    sigma.on("clickStage",() => setTooltip(null));

    setStatus("ready");
  }, []);

  useEffect(() => {
    let cancelled = false;

    axios.get(`${API}/graph`)
      .then(res => {
        if (!cancelled) buildGraph(res.data);
      })
      .catch(err => {
        if (!cancelled) {
          const msg = err?.response?.status
            ? `HTTP ${err.response.status}`
            : (err?.message ?? "Network error");
          console.error("[TransactionGraph] fetch failed:", msg, err);
          setErrMsg(msg);
          setStatus("error");
        }
      });

    return () => {
      cancelled = true;
      try { sigmaRef.current?.kill(); } catch (_) {}
      sigmaRef.current = null;
    };
  }, [buildGraph]);

  // Wrap in try/catch so a Sigma bug doesn't hard-crash
  const zoomIn    = () => { try { sigmaRef.current?.getCamera().animatedZoom({ duration: 300 }); } catch (_) {} };
  const zoomOut   = () => { try { sigmaRef.current?.getCamera().animatedUnzoom({ duration: 300 }); } catch (_) {} };
  const resetView = () => { try { sigmaRef.current?.getCamera().animatedReset({ duration: 400 }); } catch (_) {} };

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-title">
          <span className="panel-title-icon">◎</span>
          Transaction Graph
        </span>
        <span className="panel-badge cyan">
          {counts.nodes} nodes · {counts.edges} edges
        </span>
      </div>

      <div className="panel-body">
        <div className="graph-wrap">
          {status === "loading" && (
            <div className="no-data">Building graph…</div>
          )}
          {status === "error" && (
            <div className="no-data" style={{ flexDirection: "column", gap: 6 }}>
              <span style={{ color: "var(--red)" }}>Failed to load graph</span>
              {errMsg && (
                <span style={{ fontSize: 10, color: "var(--text-secondary)" }}>
                  {errMsg} — is the API running on port 8000?
                </span>
              )}
            </div>
          )}

          {/* Container must always be in the DOM so Sigma can attach */}
          <div
            ref={containerRef}
            className="graph-canvas-wrap"
            style={{ visibility: status === "ready" ? "visible" : "hidden" }}
          />

          {status === "ready" && (
            <>
              <div className="graph-controls">
                <button className="graph-btn" onClick={zoomIn}>＋ Zoom In</button>
                <button className="graph-btn" onClick={zoomOut}>－ Zoom Out</button>
                <button className="graph-btn" onClick={resetView}>⊡ Reset</button>
              </div>

              <div className="graph-legend">
                <div className="legend-item">
                  <div className="legend-dot" style={{ background: "#ff3b5c" }} />
                  <span>High risk (&gt;0.7)</span>
                </div>
                <div className="legend-item">
                  <div className="legend-dot" style={{ background: "#ff7b2e" }} />
                  <span>Medium (&gt;0.4)</span>
                </div>
                <div className="legend-item">
                  <div className="legend-dot" style={{ background: "#00e5a0" }} />
                  <span>Low risk</span>
                </div>
              </div>
            </>
          )}

          {tooltip && (
            <div
              className="graph-tooltip"
              style={{ left: tooltip.x + 14, top: tooltip.y - 10 }}
            >
              <div className="tooltip-row">
                <span className="tooltip-label">Bank</span>
                <span className="tooltip-bank">{tooltip.node.bank}</span>
              </div>
              <div className="tooltip-row">
                <span className="tooltip-label">Node</span>
                <span className="tooltip-value">{tooltip.node.id.slice(0, 8)}…</span>
              </div>
              <div className="tooltip-row">
                <span className="tooltip-label">Txns</span>
                <span className="tooltip-value">{tooltip.node.txn_count}</span>
              </div>
              <div className="tooltip-row">
                <span className="tooltip-label">Risk</span>
                <span style={{ color: nodeColor(tooltip.node.risk ?? 0), fontWeight: 600 }}>
                  {((tooltip.node.risk ?? 0) * 100).toFixed(0)}%
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}