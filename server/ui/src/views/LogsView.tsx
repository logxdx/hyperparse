import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, Download, Search, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { clearLogs, LEVELS, setLogLevel, type Level, type LogLine } from "@/lib/api";
import type { useLogs } from "@/lib/hooks";
import { cn } from "@/lib/utils";

const LEVEL_STYLE: Record<Level, { label: string; text: string; dot: string; row: string }> = {
  debug: { label: "Debug", text: "text-lv-debug", dot: "bg-lv-debug", row: "" },
  info: { label: "Info", text: "text-lv-info", dot: "bg-lv-info", row: "" },
  warning: { label: "Warning", text: "text-lv-warning", dot: "bg-lv-warning", row: "bg-lv-warning/5" },
  error: { label: "Error", text: "text-lv-error", dot: "bg-lv-error", row: "bg-lv-error/5" },
  critical: { label: "Critical", text: "text-lv-critical", dot: "bg-lv-critical", row: "bg-lv-critical/10" },
};
const SHOWN = 1500;  // rows drawn at most (the newest)

const time = (ms: number) => {
  const d = new Date(ms);
  const p = (n: number, w = 2) => String(n).padStart(w, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}.${p(d.getMilliseconds(), 3)}`;
};

function LevelBadge({ level }: { level: Level }) {
  const s = LEVEL_STYLE[level];
  return (
    <span className={cn("inline-flex w-[76px] items-center gap-1.5 text-xs font-medium", s.text)}>
      <span className={cn("size-1.5 shrink-0 rounded-full", s.dot)} />
      {s.label}
    </span>
  );
}

function Row({ l, open, onToggle }: { l: LogLine; open: boolean; onToggle: () => void }) {
  const fields = Object.entries(l.fields);
  return (
    <div
      className={cn("group cursor-pointer border-b border-border/60 px-4 py-1.5 text-[13px] hover:bg-accent/60", LEVEL_STYLE[l.level].row)}
      onClick={onToggle}
    >
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 sm:flex-nowrap">
        <span className="shrink-0 font-mono text-xs tabular-nums text-muted-foreground">{time(l.ts_ms)}</span>
        <LevelBadge level={l.level} />
        <span className="w-16 shrink-0 truncate font-mono text-xs text-muted-foreground">{l.component}</span>
        <span className="min-w-0 basis-full break-words sm:basis-auto sm:flex-1">
          <span className={cn("mr-2", l.level === "debug" && "text-muted-foreground")}>{l.msg}</span>
          {!open &&
            fields.map(([k, v]) => (
              <span key={k} className="mr-2 inline-block max-w-[32ch] truncate align-bottom font-mono text-xs text-muted-foreground">
                <span className="opacity-70">{k}=</span>
                {String(v)}
              </span>
            ))}
        </span>
      </div>
      {open && fields.length > 0 && (
        <div className="mt-1.5 mb-1 grid sm:ml-[calc(96px+76px+64px+2.25rem)] grid-cols-[max-content_1fr] gap-x-4 gap-y-0.5 rounded-md bg-muted/60 p-2 font-mono text-xs">
          {fields.map(([k, v]) => (
            <div key={k} className="contents">
              <span className="text-muted-foreground">{k}</span>
              <span className="break-all select-text">{String(v)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function LogsView({ logs, live, onLive }: { logs: ReturnType<typeof useLogs>; live: boolean; onLive: (v: boolean) => void }) {
  const [shown, setShown] = useState<string[]>(["info", "warning", "error", "critical"]);
  const [component, setComponent] = useState("all");
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState<number | null>(null);
  const [atBottom, setAtBottom] = useState(true);
  const box = useRef<HTMLDivElement>(null);

  const components = useMemo(() => [...new Set(logs.lines.map((l) => l.component))].sort(), [logs.lines]);
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return logs.lines.filter(
      (l) =>
        shown.includes(l.level) &&
        (component === "all" || l.component === component) &&
        (!q || l.msg.toLowerCase().includes(q) || JSON.stringify(l.fields).toLowerCase().includes(q)),
    );
  }, [logs.lines, shown, component, query]);
  const rows = filtered.slice(-SHOWN);
  const local = useMemo(() => {
    const c: Record<Level, number> = { debug: 0, info: 0, warning: 0, error: 0, critical: 0 };
    for (const l of logs.lines) c[l.level]++;
    return c;
  }, [logs.lines]);

  // Follow: stay at the newest line while the view is scrolled to the bottom.
  useEffect(() => {
    const el = box.current;
    if (el && live && atBottom) el.scrollTop = el.scrollHeight;
  }, [rows.length, live, atBottom]);
  const onScroll = () => {
    const el = box.current;
    if (el) setAtBottom(el.scrollHeight - el.scrollTop - el.clientHeight < 40);
  };
  const toBottom = () => {
    const el = box.current;
    if (el) el.scrollTop = el.scrollHeight;
    setAtBottom(true);
  };

  const changeLevel = async (v: string) => {
    try {
      await setLogLevel(v);
      await logs.poll();
      toast.success(`Server now logs ${v === "off" ? "nothing" : v === "critical" ? "critical lines only" : `${v} and above`}`);
    } catch (e) {
      toast.error(`Cannot change the level: ${(e as Error).message}`);
    }
  };
  const clear = async () => {
    try {
      await clearLogs();
      logs.reset();
      toast.success("Logs cleared");
    } catch (e) {
      toast.error(`Cannot clear: ${(e as Error).message}`);
    }
  };
  const download = () => {
    const blob = new Blob([filtered.map((l) => JSON.stringify(l)).join("\n") + "\n"], { type: "application/x-ndjson" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `hyperparse-logs-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.jsonl`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  return (
    <div className="flex h-full flex-col p-4 md:p-6">
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border bg-card shadow-xs">
        <div className="flex flex-wrap items-center gap-3 border-b px-4 py-3">
          <div className="max-w-full overflow-x-auto [scrollbar-width:none]">
          <ToggleGroup type="multiple" variant="outline" size="sm" value={shown} onValueChange={(v) => setShown(v)}>
            {LEVELS.map((lv) => (
              <ToggleGroupItem key={lv} value={lv} className="gap-1.5 px-2.5 text-xs" aria-label={`Show ${lv}`}>
                <span className={cn("size-1.5 rounded-full", LEVEL_STYLE[lv].dot)} />
                {LEVEL_STYLE[lv].label}
                <span className="tabular-nums text-muted-foreground">{local[lv]}</span>
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
          </div>
          <Select value={component} onValueChange={setComponent}>
            <SelectTrigger size="sm" className="w-40 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All components</SelectItem>
              {components.map((c) => (
                <SelectItem key={c} value={c} className="font-mono text-xs">
                  {c}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <div className="relative w-full sm:w-56">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search messages and fields" className="h-8 pl-8 text-xs" />
          </div>
          <div className="flex flex-wrap items-center gap-3 sm:ml-auto">
            <div className="flex items-center gap-2">
              <Switch id="follow" checked={live} onCheckedChange={onLive} />
              <Label htmlFor="follow" className="text-xs font-normal">Follow</Label>
            </div>
            <div className="flex items-center gap-2">
              <Label className="text-xs font-normal text-muted-foreground">Server level</Label>
              <Select value={logs.serverLevel} onValueChange={changeLevel}>
                <SelectTrigger size="sm" className="w-28 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {[...LEVELS, "off" as const].map((lv) => (
                    <SelectItem key={lv} value={lv} className="text-xs">
                      {lv === "off" ? "Off" : LEVEL_STYLE[lv].label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button variant="outline" size="icon" className="size-8" onClick={download} disabled={!filtered.length} aria-label="Download">
                  <Download />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Download the filtered lines (JSON Lines)</TooltipContent>
            </Tooltip>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button variant="outline" size="icon" className="size-8" onClick={clear} aria-label="Clear">
                  <Trash2 />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Clear the server's kept lines</TooltipContent>
            </Tooltip>
          </div>
        </div>
        <div className="relative min-h-0 flex-1">
          <div ref={box} onScroll={onScroll} className="absolute inset-0 overflow-x-hidden overflow-y-auto">
            {rows.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-1 text-sm text-muted-foreground">
                {logs.error ? "Cannot reach the server." : logs.lines.length ? "No lines match the filters." : "No log lines yet."}
                {!logs.error && logs.serverLevel !== "debug" && (
                  <span className="text-xs">The server logs {logs.serverLevel} and above; set Server level to Debug for details.</span>
                )}
              </div>
            ) : (
              <>
                {filtered.length > rows.length && (
                  <div className="px-4 py-2 text-center text-xs text-muted-foreground">
                    showing the newest {rows.length} of {filtered.length} matching lines
                  </div>
                )}
                {rows.map((l) => (
                  <Row key={l.seq} l={l} open={open === l.seq} onToggle={() => setOpen(open === l.seq ? null : l.seq)} />
                ))}
              </>
            )}
          </div>
          {!atBottom && rows.length > 0 && (
            <Button size="sm" variant="secondary" className="absolute right-4 bottom-4 shadow-md" onClick={toBottom}>
              <ArrowDown /> Newest
            </Button>
          )}
        </div>
        <div className="flex items-center justify-between border-t px-4 py-2 text-xs text-muted-foreground">
          <span>
            {filtered.length} of {logs.lines.length} lines · server keeps the last 5000
          </span>
          <span className="flex items-center gap-1.5">
            <span className={cn("size-1.5 rounded-full", logs.error ? "bg-lv-error" : live ? "animate-pulse bg-lv-info" : "bg-muted-foreground/50")} />
            {logs.error ? "disconnected" : live ? "live" : "paused"}
          </span>
        </div>
      </div>
    </div>
  );
}
