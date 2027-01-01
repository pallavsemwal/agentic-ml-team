import { Moon, Sun } from "lucide-react";
import { Component, type ReactNode, useEffect } from "react";
import { Link, Route, Routes, useLocation } from "react-router";
import { setPace, useApi } from "./api";
import { CommandsButton } from "./components/Commands";
import { Empty, Notice } from "./components/ui";
import { DatasetPage } from "./pages/Dataset";
import { HomePage } from "./pages/Home";
import { RunView } from "./pages/Run";
import { TryView } from "./pages/Try";
import { VersionPage } from "./pages/Version";
import { useTheme } from "./theme";
import type { Session } from "./types";

/** An error in drawing one page says so there, and the rest of the app goes on. */
class Guard extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return <Notice tone="bad">{`This page cannot be drawn: ${error.message}. Reload it, or go to another.`}</Notice>;
  }
}

export function App() {
  const { dark, toggle } = useTheme();
  const { pathname } = useLocation();
  const session = useApi<Session>("/session", false).data;
  useEffect(() => {
    if (session) setPace(session.refresh_s, session.idle_refresh_s);
  }, [session]);
  useEffect(() => {
    window.scrollTo(0, 0); // Chrome returns a promise here, which is no clean-up function.
  }, [pathname]);
  return (
    <>
      <a className="skip" href="#content">
        Skip to the content
      </a>
      <header className="top">
        <Link to="/" className="brand" aria-label="mlteam, all datasets">
          <svg viewBox="0 0 32 32" aria-hidden>
            <path d="M6 24V9l10 9 10-9v15" />
            <circle cx="26" cy="9" r="3.4" />
          </svg>
          mlteam
        </Link>
        <div className="top-side">
          <CommandsButton />
          <button
            type="button"
            className="quiet-button"
            onClick={toggle}
            aria-label={dark ? "Use light colours" : "Use dark colours"}
          >
            {dark ? <Sun className="icon" aria-hidden /> : <Moon className="icon" aria-hidden />}
          </button>
        </div>
      </header>
      <main id="content" tabIndex={-1}>
        <Guard key={pathname}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/datasets/:name" element={<DatasetPage />} />
            <Route path="/datasets/:name/:version" element={<VersionPage />} />
            <Route path="/runs/:id" element={<RunView />} />
            <Route path="/runs/:id/tries/:name" element={<TryView />} />
            <Route path="*" element={<Empty>There is no such page. Start again from all datasets.</Empty>} />
          </Routes>
        </Guard>
      </main>
    </>
  );
}
