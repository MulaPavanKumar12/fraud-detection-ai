import React from "react";
import { Link, useLocation } from "react-router-dom";

const links = [
  { to: "/", label: "Dashboard" },
  { to: "/predict", label: "Check Transactions" },
];

export default function NavBar() {
  const location = useLocation();
  return (
    <header className="border-b border-white/5 sticky top-0 z-20 bg-slate-950/90 backdrop-blur">
      <div className="max-w-6xl mx-auto flex items-center justify-between px-6 py-4">
        <Link to="/" className="flex items-center gap-2">
          <span className="text-signal-400 text-xl">🛡️</span>
          <span className="font-display text-lg text-slate-100 tracking-wide">Fraud Shield AI</span>
        </Link>
        <nav className="flex items-center gap-6 text-sm">
          {links.map((l) => (
            <Link
              key={l.to}
              to={l.to}
              className={`transition-colors ${
                location.pathname === l.to ? "text-signal-400 font-semibold" : "hover:text-signal-400"
              }`}
            >
              {l.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
