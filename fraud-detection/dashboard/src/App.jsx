import { useEffect, useState } from "react";
import { LiveFeed }         from "./components/LiveFeed";
import { AlertList }        from "./components/AlertList";
import { TransactionGraph } from "./components/TransactionGraph";
import { StatsPanel }       from "./components/StatsPanel";

function HeaderClock() {
  const [time, setTime] = useState(() =>
    new Date().toLocaleTimeString("en-IN", { hour12: false })
  );
  useEffect(() => {
    const id = setInterval(
      () => setTime(new Date().toLocaleTimeString("en-IN", { hour12: false })),
      1000
    );
    return () => clearInterval(id);
  }, []);
  return <span className="header-time">{time} IST</span>;
}

export default function App() {
  return (
    <div className="app-shell">
      <header className="header">
        <div className="header-title">
          <div className="header-logo" />
          FraudShield — Federated Threat Intelligence
        </div>
        <div className="header-badges">
          <span className="bank-badge">HDFC · CONNECTED</span>
          <span className="bank-badge">SBI · CONNECTED</span>
          <span className="bank-badge">ICICI · CONNECTED</span>
        </div>
        <HeaderClock />
      </header>

      <div className="grid-2x2">
        <LiveFeed />
        <AlertList />
        <TransactionGraph />
        <StatsPanel />
      </div>
    </div>
  );
}