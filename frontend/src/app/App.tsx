import { Navigate, NavLink, Route, Routes, useNavigate } from "react-router-dom";
import { useHealth, useLogout, useMe } from "../shared/api/hooks";
import { ReadPage } from "../features/reading/ReadPage";
import { StudiesPage } from "../features/studies/StudiesPage";
import { StudyPage } from "../features/studies/StudyPage";
import { ResultsPage } from "../features/results/ResultsPage";
import { ModelPage } from "../features/model/ModelPage";
import { LoginPage } from "../features/auth/LoginPage";

const NAV = [
  { to: "/read", label: "Read a mammogram" },
  { to: "/studies", label: "My studies" },
  { to: "/results", label: "Results" },
  { to: "/model", label: "About the model" },
];

export function App() {
  const health = useHealth();
  const me = useMe();
  const logout = useLogout();
  const navigate = useNavigate();

  const status = health.isError
    ? { cls: "down", text: "API unreachable", title: String(health.error) }
    : !health.data
      ? { cls: "wait", text: "Connecting", title: undefined }
      : health.data.status === "ok"
        ? { cls: "up", text: `Model ready · ${health.data.active_model}`, title: undefined }
        : { cls: "down", text: "Model not ready", title: health.data.detail ?? undefined };

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true">
            <rect x="5" y="4" width="22" height="24" rx="3" fill="var(--lightbox)" />
            <path d="M10 8c7 2.5 10.5 7 10.5 11.5S17 25 10 24" fill="none" stroke="var(--room)" strokeWidth="2.2" />
            <circle cx="16" cy="16.5" r="2.6" fill="var(--grease)" />
          </svg>
          <span className="brand-name">Mammogram AI</span>
          <span className="brand-sub">Research studio</span>
        </div>
        <nav className="tabs" aria-label="Sections">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} className={({ isActive }) => `tab ${isActive ? "active" : ""}`}>{n.label}</NavLink>
          ))}
        </nav>
        <div className="top-right">
          <div className={`status ${status.cls}`} title={status.title}>
            <span className="dot" aria-hidden="true" />
            {status.text}
          </div>
          {me.data?.authenticated ? (
            <div className="user">
              <span>{me.data.username}</span>
              <button className="link" onClick={() => logout.mutate(undefined, { onSuccess: () => navigate("/read") })}>Sign out</button>
            </div>
          ) : (
            <NavLink className="link" to="/login">Sign in</NavLink>
          )}
        </div>
      </header>

      <p className="disclaimer">
        For research and teaching only. Not a medical device: do not use it to diagnose, screen or treat anyone.
        Upload de-identified images only. Readings are not stored unless you choose to save them.
      </p>

      <main>
        <Routes>
          <Route path="/" element={<Navigate to="/read" replace />} />
          <Route path="/read" element={<ReadPage ready={health.data?.status === "ok"} />} />
          <Route path="/studies" element={<StudiesPage />} />
          <Route path="/studies/:id" element={<StudyPage />} />
          <Route path="/results" element={<ResultsPage />} />
          <Route path="/model" element={<ModelPage />} />
          <Route path="/login" element={<LoginPage />} />
          <Route path="*" element={<p className="muted">Page not found.</p>} />
        </Routes>
      </main>
    </div>
  );
}
