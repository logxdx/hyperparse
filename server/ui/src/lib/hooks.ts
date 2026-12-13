import { useCallback, useEffect, useRef, useState } from "react";
import { getLogs, getModels, type Level, type LogLine, type ModelsStatus } from "./api";

// GET /models every `ms` (faster while a model switch runs); null status = server unreachable.
export function useModels(paused: boolean) {
  const [status, setStatus] = useState<ModelsStatus | null>(null);
  const [error, setError] = useState(false);
  const refresh = useCallback(async () => {
    try {
      setStatus(await getModels());
      setError(false);
    } catch {
      setError(true);
    }
  }, []);
  const switching = ["preparing", "loading"].includes(status?.model_switch?.state ?? "");
  useEffect(() => {
    refresh();
    const t = setInterval(() => !paused && refresh(), switching ? 1000 : 5000);
    return () => clearInterval(t);
  }, [refresh, paused, switching]);
  return { status, error, refresh, switching };
}

const KEEP = 5000;

// The server's log lines: polls GET /logs for lines newer than the last seen one.
export function useLogs(live: boolean) {
  const [lines, setLines] = useState<LogLine[]>([]);
  const [serverLevel, setServerLevel] = useState<Level | "off">("info");
  const [counts, setCounts] = useState<Record<Level, number>>({ debug: 0, info: 0, warning: 0, error: 0, critical: 0 });
  const [error, setError] = useState(false);
  const last = useRef(0);
  const poll = useCallback(async () => {
    try {
      const r = await getLogs(last.current);
      if (r.last_seq < last.current) {  // the server restarted or was cleared: start over
        last.current = 0;
        setLines([]);
        return;
      }
      if (r.lines.length) {
        last.current = r.lines[r.lines.length - 1].seq;
        setLines((old) => {
          // Overlapping polls can return the same lines: keep each seq once.
          const top = old.length ? old[old.length - 1].seq : 0;
          const fresh = r.lines.filter((l) => l.seq > top);
          return fresh.length ? [...old, ...fresh].slice(-KEEP) : old;
        });
      }
      setServerLevel(r.level);
      setCounts(r.counts);
      setError(false);
    } catch {
      setError(true);
    }
  }, []);
  useEffect(() => {
    poll();
    if (!live) return;
    const t = setInterval(poll, 1000);
    return () => clearInterval(t);
  }, [poll, live]);
  const reset = useCallback(() => setLines([]), []);
  return { lines, serverLevel, counts, error, poll, reset };
}

export function useTheme() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const toggle = useCallback(() => {
    setDark((d) => {
      const next = !d;
      document.documentElement.classList.toggle("dark", next);
      try {
        localStorage.setItem("hp-theme", next ? "dark" : "light");
      } catch {
        /* private mode */
      }
      return next;
    });
  }, []);
  return { dark, toggle };
}
