import { useEffect, useRef, useState } from "react";
import { FileText, Moon, ScrollText, Sun } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Toaster } from "@/components/ui/sonner";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { useLogs, useModels, useTheme } from "@/lib/hooks";
import { LogsView } from "@/views/LogsView";
import { ParseView } from "@/views/ParseView";
import type { ModelsStatus } from "@/lib/api";

type View = "parse" | "logs";
const gb = (mib?: number) => ((mib ?? 0) / 1024).toFixed(1) + " GB";

function StatusBadges({ status, error }: { status: ModelsStatus | null; error: boolean }) {
  if (error) return <Badge variant="destructive">server unreachable</Badge>;
  if (!status) return <Badge variant="outline">connecting…</Badge>;
  const g = status.gpu ?? {};
  const q = status.queue ?? {};
  const c = status.config ?? {};
  return (
    <div className="hidden flex-wrap items-center justify-end gap-1.5 md:flex">
      {g.name && (
        <Badge variant="outline" className="font-normal text-muted-foreground">
          {g.name.replace("NVIDIA GeForce ", "")} · {gb(g.total_mib)}
          {g.used_mib ? ` · ${gb(g.used_mib)} used` : ""}
        </Badge>
      )}
      {!!g.left_out?.length && (
        <Badge variant="outline" className="border-lv-warning/40 font-normal text-lv-warning">
          low GPU memory: no {g.left_out.join(", ")}
        </Badge>
      )}
      <Badge variant="outline" className="gap-1.5 font-normal">
        <span className={`size-1.5 rounded-full ${status.loaded ? "bg-lv-info" : "bg-muted-foreground/50"}`} />
        {status.loaded ? "models loaded" : "models load on first parse"}
      </Badge>
      {!!(q.running || q.waiting) && (
        <Badge variant="outline" className="border-lv-warning/40 font-normal text-lv-warning">
          {q.running} running · {q.waiting} waiting
        </Badge>
      )}
      {c.det_model && (
        <Badge variant="outline" className="font-normal text-muted-foreground">
          OCR {c.det_model} / {c.rec_model}
        </Badge>
      )}
    </div>
  );
}

export default function App() {
  const [view, setView] = useState<View>(() => (location.hash === "#logs" ? "logs" : "parse"));
  const [running, setRunning] = useState(false);
  const [live, setLive] = useState(true);
  const models = useModels(running);
  const logs = useLogs(live || view !== "logs");
  const theme = useTheme();

  // Problems logged since the Logs view was last open.
  const seen = useRef(0);
  const problems = logs.counts.warning + logs.counts.error + logs.counts.critical;
  if (view === "logs") seen.current = problems;
  const unseen = Math.max(0, problems - seen.current);

  useEffect(() => {
    history.replaceState(null, "", view === "logs" ? "#logs" : location.pathname + location.search);
  }, [view]);

  return (
    <TooltipProvider delayDuration={300}>
      <div className="flex h-full flex-col">
        <header className="flex h-14 shrink-0 items-center gap-4 border-b bg-card px-4 md:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex size-7 items-center justify-center rounded-md bg-primary text-primary-foreground">
              <span className="text-sm font-bold">h</span>
            </div>
            <div className="leading-tight">
              <div className="text-sm font-semibold">hyperparse</div>
              <div className="hidden text-xs text-muted-foreground sm:block">PDF → Markdown on the GPU</div>
            </div>
          </div>
          <Tabs value={view} onValueChange={(v) => setView(v as View)} className="ml-2">
            <TabsList>
              <TabsTrigger value="parse" className="gap-1.5 px-3">
                <FileText className="size-3.5" /> Parse
              </TabsTrigger>
              <TabsTrigger value="logs" className="gap-1.5 px-3">
                <ScrollText className="size-3.5" /> Logs
                {unseen > 0 && (
                  <span className="ml-0.5 rounded-full bg-lv-error px-1.5 text-[10px] font-semibold leading-4 text-white">
                    {unseen > 99 ? "99+" : unseen}
                  </span>
                )}
              </TabsTrigger>
            </TabsList>
          </Tabs>
          <div className="ml-auto flex items-center gap-2">
            <StatusBadges status={models.status} error={models.error} />
            <Tooltip>
              <TooltipTrigger asChild>
                <Button variant="ghost" size="icon" onClick={theme.toggle} aria-label="Toggle theme">
                  {theme.dark ? <Sun /> : <Moon />}
                </Button>
              </TooltipTrigger>
              <TooltipContent>{theme.dark ? "Light theme" : "Dark theme"}</TooltipContent>
            </Tooltip>
          </div>
        </header>
        <main className="min-h-0 flex-1">
          <div className={view === "parse" ? "h-full" : "hidden"}>
            <ParseView models={models} onRunning={setRunning} />
          </div>
          {view === "logs" && <LogsView logs={logs} live={live} onLive={setLive} />}
        </main>
      </div>
      <Toaster theme={theme.dark ? "dark" : "light"} position="bottom-right" />
    </TooltipProvider>
  );
}
