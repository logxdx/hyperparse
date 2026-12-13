// hyperparse_server's HTTP API, as the UI uses it (server/routes.h has the full description).

export interface ModelsStatus {
  loaded: boolean;
  gpu?: { name?: string; total_mib?: number; used_mib?: number; sm?: number; left_out?: string[] };
  queue?: { running?: number; waiting?: number };
  config?: { det_model?: string; rec_model?: string; ocr?: boolean; [k: string]: unknown };
  model_switch?: { state?: string; det_model?: string; rec_model?: string; message?: string };
}

export type Level = "debug" | "info" | "warning" | "error" | "critical";
export const LEVELS: Level[] = ["debug", "info", "warning", "error", "critical"];

export interface LogLine {
  seq: number;
  ts_ms: number;
  level: Level;
  component: string;
  msg: string;
  fields: Record<string, string | number | boolean>;
}

export interface LogsResponse {
  lines: LogLine[];
  last_seq: number;
  level: Level | "off";
  counts: Record<Level, number>;
}

export interface PageImage {
  file: string;
  kind: string;
  w: number;
  h: number;
  png_base64: string;
}

export interface PageEvent {
  event: "page" | "page_error";
  page: number;
  route?: string;
  markdown?: string;
  error?: string;
  images?: PageImage[];
  [k: string]: unknown;
}

export interface ParseStats {
  wall_ms: number;
  load_ms?: number;
  failed?: number;
  routes?: { native?: number; partial?: number; full_ocr?: number };
  [k: string]: unknown;
}

export interface ParseOptions {
  ocr: string;
  dpi: string;
  formulas: string;
  tables: string;
  order: string;
  extract: string;
}

async function errorText(r: Response): Promise<string> {
  try {
    const j = await r.json();
    if (j.error) return j.error.message || j.error.code;
  } catch {
    /* not JSON */
  }
  return `${r.status} ${r.statusText}`;
}

export async function getModels(): Promise<ModelsStatus> {
  const r = await fetch("/models");
  if (!r.ok) throw new Error(await errorText(r));
  return r.json();
}

export async function switchModels(det: string, rec: string): Promise<void> {
  const r = await fetch(`/models/config?det=${encodeURIComponent(det)}&rec=${encodeURIComponent(rec)}`, { method: "POST" });
  if (!r.ok) throw new Error(await errorText(r));
}

export async function getLogs(after: number, limit = 2000): Promise<LogsResponse> {
  const r = await fetch(`/logs?after=${after}&limit=${limit}`);
  if (!r.ok) throw new Error(await errorText(r));
  return r.json();
}

export async function setLogLevel(level: string): Promise<void> {
  const r = await fetch(`/logs/level?level=${level}`, { method: "PUT" });
  if (!r.ok) throw new Error(await errorText(r));
}

export async function clearLogs(): Promise<void> {
  const r = await fetch("/logs/clear", { method: "POST" });
  if (!r.ok) throw new Error(await errorText(r));
}

export interface StreamHandlers {
  onMeta(pages: number): void;
  onPage(p: PageEvent): void;
  onEnd(stats: ParseStats): void;
}

// POST /parse/stream: NDJSON events, pages as they complete.
export async function parseStream(file: File, o: ParseOptions, h: StreamHandlers, signal?: AbortSignal) {
  const q = new URLSearchParams({ ocr: o.ocr, dpi: o.dpi, formulas: o.formulas, tables: o.tables, order: o.order });
  if (o.extract) q.set("extract", o.extract);
  const resp = await fetch("/parse/stream?" + q, {
    method: "POST",
    headers: { "Content-Type": "application/pdf" },
    body: file,
    signal,
  });
  if (!resp.ok || !resp.body) throw new Error(await errorText(resp));
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      const ev = JSON.parse(line);
      if (ev.event === "meta") h.onMeta(ev.pages);
      else if (ev.event === "page" || ev.event === "page_error") h.onPage(ev);
      else if (ev.event === "end") h.onEnd(ev.stats);
      else if (ev.event === "error") throw new Error(ev.message || ev.code);
    }
  }
}
