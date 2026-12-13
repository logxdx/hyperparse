import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Copy, Download, FileUp, Loader2, Play } from "lucide-react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { parseStream, switchModels, type PageEvent, type ParseOptions, type ParseStats } from "@/lib/api";
import type { useModels } from "@/lib/hooks";
import { renderMarkdown, typesetMath, type ImageMap } from "@/lib/markdown";
import { cn } from "@/lib/utils";
import { PdfPane, type PdfPaneHandle } from "./PdfPane";

type Tab = "preview" | "markdown" | "json" | "images";

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <div className="flex items-center justify-between gap-3" title={hint}>
      <Label className="text-sm font-normal text-muted-foreground">{label}</Label>
      {children}
    </div>
  );
}

function Choice({ value, onChange, items, disabled }: {
  value: string; onChange: (v: string) => void; items: [string, string][]; disabled?: boolean;
}) {
  return (
    <Select value={value} onValueChange={onChange} disabled={disabled}>
      <SelectTrigger size="sm" className="w-36">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {items.map(([v, l]) => (
          <SelectItem key={v || "none"} value={v || "none"}>{l}</SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function Stat({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="text-xs text-muted-foreground">{k}</div>
      <div className="text-lg font-semibold tabular-nums">{v}</div>
    </div>
  );
}

const pageMarkdown = (p: PageEvent) =>
  p.event === "page_error" || p.error ? `<!-- page ${p.page + 1}: failed: ${p.error} -->` : `<!-- page ${p.page + 1} -->\n\n${p.markdown ?? ""}`;

export function ParseView({ models, onRunning }: { models: ReturnType<typeof useModels>; onRunning: (r: boolean) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [opts, setOpts] = useState<ParseOptions>({ ocr: "auto", dpi: "150", formulas: "1", tables: "1", order: "1", extract: "" });
  const [running, setRunning] = useState(false);
  const [pages, setPages] = useState<PageEvent[]>([]);
  const [total, setTotal] = useState(0);
  const [stats, setStats] = useState<ParseStats | null>(null);
  const [msg, setMsg] = useState<{ text: string; err?: boolean }>({ text: "" });
  const [tab, setTab] = useState<Tab>("preview");
  const [showPdf, setShowPdf] = useState(true);
  const [sync, setSync] = useState(true);
  const [nativePdf, setNativePdf] = useState(false);
  const [over, setOver] = useState(false);
  const [now, setNow] = useState(0);
  const t0 = useRef(0);
  const buffer = useRef<PageEvent[]>([]);
  const fileInput = useRef<HTMLInputElement>(null);
  const view = useRef<HTMLDivElement>(null);
  const pdf = useRef<PdfPaneHandle>(null);

  // OCR model switch
  const cfg = models.status?.config ?? {};
  const sw = models.status?.model_switch ?? {};
  const [det, setDet] = useState<string | null>(null);
  const [rec, setRec] = useState<string | null>(null);
  const dirty = det !== null || rec !== null;
  const ocrOff = cfg.ocr === false;

  useEffect(() => onRunning(running), [running, onRunning]);

  const choose = useCallback((f?: File | null) => {
    if (!f) return;
    if (!/\.pdf$/i.test(f.name) && f.type !== "application/pdf") return void toast.error("That is not a PDF");
    setFile(f);
    if (!running) {
      setPages([]);
      setTotal(0);
      setStats(null);
      setMsg({ text: "" });
    }
  }, [running]);

  useEffect(() => {
    const prevent = (e: DragEvent) => e.preventDefault();
    const dropAnywhere = (e: DragEvent) => {
      e.preventDefault();
      choose(e.dataTransfer?.files[0]);
    };
    document.addEventListener("dragover", prevent);
    document.addEventListener("drop", dropAnywhere);
    return () => {
      document.removeEventListener("dragover", prevent);
      document.removeEventListener("drop", dropAnywhere);
    };
  }, [choose]);

  const parse = async () => {
    if (!file || running) return;
    buffer.current = [];
    setPages([]);
    setTotal(0);
    setStats(null);
    setRunning(true);
    t0.current = performance.now();
    setMsg({ text: "Uploading…" });
    const tick = setInterval(() => {
      setNow(performance.now());
      setPages([...buffer.current]);
    }, 300);
    try {
      let end: ParseStats | null = null;
      await parseStream(file, opts, {
        onMeta: (n) => {
          setTotal(n);
          setMsg({ text: `Parsing ${n} page${n === 1 ? "" : "s"}…` });
        },
        onPage: (p) => {
          buffer.current[p.page] = p;
        },
        onEnd: (s) => {
          end = s;
          setStats(s);
        },
      });
      const s = end as ParseStats | null;
      if (s) {
        const r = s.routes ?? {};
        setMsg({
          text: `Done · ${r.native ?? 0} text layer, ${r.partial ?? 0} partial OCR, ${r.full_ocr ?? 0} full OCR` +
            (s.failed ? ` · ${s.failed} failed` : "") + ((s.load_ms ?? 0) > 1 ? ` · model load ${((s.load_ms ?? 0) / 1000).toFixed(1)} s` : ""),
        });
      }
    } catch (e) {
      setMsg({ text: (e as Error).message || String(e), err: true });
      toast.error(`Parse failed: ${(e as Error).message}`);
    } finally {
      clearInterval(tick);
      setPages([...buffer.current]);
      setNow(performance.now());
      setRunning(false);
      models.refresh();
    }
  };

  const applyModels = async () => {
    try {
      await switchModels(det ?? cfg.det_model ?? "tiny", rec ?? cfg.rec_model ?? "tiny");
      setDet(null);
      setRec(null);
      toast.success("Switching OCR models");
    } catch (e) {
      toast.error(`Switch failed: ${(e as Error).message}`);
    }
    models.refresh();
  };

  // ── output ──
  const ordered = useMemo(() => pages.filter(Boolean).sort((a, b) => a.page - b.page), [pages]);
  const images: ImageMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const p of ordered) for (const im of p.images ?? []) m.set(im.file, "data:image/png;base64," + im.png_base64);
    return m;
  }, [ordered]);
  const done = ordered.length;
  const secs = stats ? stats.wall_ms / 1000 : running ? (now - t0.current) / 1000 : 0;
  const ocrPages = ordered.filter((p) => p.route && p.route !== "native").length;
  const docMarkdown = () => ordered.map(pageMarkdown).join("\n\n");
  const docJson = (forView = false) => {
    const ps = ordered.map(({ event: _e, ...p }) =>
      !forView || !p.images ? p : { ...p, images: p.images.map(({ png_base64, ...im }) => ({ ...im, png_base64: `<${png_base64.length} base64 characters>` })) });
    return JSON.stringify({ pages: ps, stats }, null, 2);
  };
  const previewHtml = useMemo(
    () =>
      ordered
        .map((p) => {
          const route = p.route ? `<span class="rounded border px-1.5 text-[11px] text-muted-foreground">${p.route.replace("_", " ")}</span>` : "";
          const sep = `<div data-page="${p.page}" class="mt-6 mb-2 flex items-center gap-2 border-b pb-1 text-xs font-medium text-muted-foreground first:mt-0"><span>Page ${p.page + 1}</span>${route}</div>`;
          const body = p.error
            ? `<div class="rounded-md border border-lv-error/40 bg-lv-error/5 p-3 text-sm text-lv-error">failed: ${p.error.replace(/</g, "&lt;")}</div>`
            : renderMarkdown(p.markdown ?? "", images);
          return sep + body;
        })
        .join(""),
    [ordered, images],
  );
  useEffect(() => {
    if (tab === "preview" && view.current) typesetMath(view.current);
  }, [previewHtml, tab]);

  // ── scroll sync: the same page, at the same fraction of it, in the other pane ──
  const lock = useRef<HTMLElement | null>(null);
  const lockTimer = useRef(0);
  const syncFrom = useCallback((src: HTMLElement | null) => {
    const pdfEl = pdf.current?.el, viewEl = view.current;
    if (!src || !pdfEl || !viewEl || !sync || nativePdf || !showPdf || !file || tab === "json") return;
    if (lock.current && lock.current !== src) return;
    const dst = src === pdfEl ? viewEl : pdfEl;
    const anchors = (pane: HTMLElement) => {
      const top0 = pane.getBoundingClientRect().top - pane.scrollTop;
      return [...pane.querySelectorAll<HTMLElement>("[data-page]")].map((el) => ({ page: +el.dataset.page!, top: el.getBoundingClientRect().top - top0 }));
    };
    const a = anchors(src), b = anchors(dst);
    if (!a.length || !b.length) return;
    const y = src.scrollTop + 8;
    let i = 0;
    while (i + 1 < a.length && a[i + 1].top <= y) i++;
    const aEnd = i + 1 < a.length ? a[i + 1].top : src.scrollHeight;
    const frac = Math.min(1, Math.max(0, (y - a[i].top) / Math.max(1, aEnd - a[i].top)));
    let j = b.findIndex((x) => x.page >= a[i].page);
    if (j < 0) j = b.length - 1;
    const exact = b[j].page === a[i].page;
    if (!exact && j > 0) j--;
    const bEnd = j + 1 < b.length ? b[j + 1].top : dst.scrollHeight;
    lock.current = src;
    dst.scrollTop = b[j].top - 8 + (exact ? frac * (bEnd - b[j].top) : 0);
    clearTimeout(lockTimer.current);
    lockTimer.current = window.setTimeout(() => (lock.current = null), 120);
    const cur = src === pdfEl ? a[i].page : b[j].page;
    pdfEl.querySelectorAll<HTMLElement>(".pdfpage").forEach((el) => (el.dataset.current = String(+el.dataset.page! === cur && done > 0)));
  }, [sync, nativePdf, showPdf, file, tab, done]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(tab === "json" ? docJson() : docMarkdown());
      toast.success(tab === "json" ? "JSON copied" : "Markdown copied");
    } catch {
      toast.error("Copy failed");
    }
  };
  const download = () => {
    const json = tab === "json";
    const blob = new Blob([json ? docJson() : docMarkdown()], { type: json ? "application/json" : "text/markdown" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = (file ? file.name.replace(/\.pdf$/i, "") : "document") + (json ? ".json" : ".md");
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  const set = (k: keyof ParseOptions) => (v: string) => setOpts((o) => ({ ...o, [k]: v === "none" ? "" : v }));
  const splitPdf = !!file && showPdf;
  const switching = models.switching;

  return (
    <div className="grid h-full grid-cols-1 gap-4 overflow-y-auto p-4 md:p-6 lg:grid-cols-[320px_1fr] lg:overflow-hidden">
      <aside className="flex flex-col gap-4 [scrollbar-width:thin] lg:overflow-y-auto lg:pr-1 lg:pb-1">
        <Card className="gap-0 py-3">
          <CardContent className="px-3">
            <button
              type="button"
              onClick={() => fileInput.current?.click()}
              onDragEnter={(e) => (e.preventDefault(), setOver(true))}
              onDragOver={(e) => (e.preventDefault(), setOver(true))}
              onDragLeave={() => setOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setOver(false);
                choose(e.dataTransfer.files[0]);
              }}
              className={cn(
                "flex w-full flex-col items-center gap-2 rounded-lg border-2 border-dashed px-4 py-6 text-center transition-colors",
                over ? "border-primary bg-accent" : "border-border hover:border-muted-foreground/40 hover:bg-accent/50",
              )}
            >
              <div className="flex size-10 items-center justify-center rounded-full bg-muted">
                <FileUp className="size-5 text-muted-foreground" />
              </div>
              {file ? (
                <div className="w-full">
                  <div className="truncate text-sm font-medium">{file.name}</div>
                  <div className="text-xs text-muted-foreground">{(file.size / 1048576).toFixed(1)} MB · click to change</div>
                </div>
              ) : (
                <div>
                  <div className="text-sm font-medium">Drop a PDF here</div>
                  <div className="text-xs text-muted-foreground">or click to choose a file</div>
                </div>
              )}
            </button>
            <input ref={fileInput} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => choose(e.target.files?.[0])} />
          </CardContent>
        </Card>

        <Card className="gap-4 py-4">
          <CardHeader className="px-4">
            <CardTitle className="text-sm">Options</CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-3 px-4">
            <Field label="OCR">
              <Choice value={opts.ocr} onChange={set("ocr")} items={[["auto", "auto"], ["all", "every page"], ["none", "off"]]} />
            </Field>
            <Field label="OCR render DPI">
              <Input type="number" min={36} max={600} step={10} value={opts.dpi} onChange={(e) => set("dpi")(e.target.value)} className="h-8 w-36" />
            </Field>
            <Field label="Formulas">
              <Choice value={opts.formulas} onChange={set("formulas")} items={[["1", "on"], ["0", "off"]]} />
            </Field>
            <Field label="Tables">
              <Choice value={opts.tables} onChange={set("tables")} items={[["1", "LayoutNet"], ["0", "text geometry"]]} />
            </Field>
            <Field label="Reading order">
              <Choice value={opts.order} onChange={set("order")} items={[["1", "OrderNet"], ["0", "XY-cut"]]} />
            </Field>
            <Field label="Extract images" hint="Save layout regions as images: pictures (incl. charts), chemical structures and stamps; tables; formulas">
              <Choice
                value={opts.extract || "none"}
                onChange={set("extract")}
                items={[["", "none"], ["images", "pictures"], ["tables", "tables"], ["formulas", "formulas"], ["images,tables", "pictures + tables"], ["all", "all three"]]}
              />
            </Field>
            <Button className="mt-1 w-full" disabled={!file || running || switching} onClick={parse}>
              {running ? <Loader2 className="animate-spin" /> : <Play />}
              {running ? "Parsing…" : "Parse"}
            </Button>
          </CardContent>
        </Card>

        <Card className="gap-4 py-4">
          <CardHeader className="px-4">
            <CardTitle className="text-sm">OCR models</CardTitle>
            <CardDescription className="text-xs">PP-OCRv6 tiers; switched between documents.</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3 px-4">
            <Field label="Detector">
              <Choice value={det ?? cfg.det_model ?? "tiny"} onChange={setDet} disabled={ocrOff || switching}
                items={[["tiny", "tiny"], ["small", "small"], ["medium", "medium"]]} />
            </Field>
            <Field label="Recognizer">
              <Choice value={rec ?? cfg.rec_model ?? "tiny"} onChange={setRec} disabled={ocrOff || switching}
                items={[["tiny", "tiny"], ["small", "small"], ["medium", "medium"], ["nano", "nano"]]} />
            </Field>
            <Button variant="outline" className="w-full" disabled={!dirty || switching || ocrOff} onClick={applyModels}>
              {switching && <Loader2 className="animate-spin" />}
              Apply
            </Button>
            {(ocrOff || switching || sw.state === "failed" || dirty) && (
              <p className={cn("text-xs", sw.state === "failed" ? "text-lv-error" : "text-muted-foreground")}>
                {ocrOff ? "OCR is off on this server."
                  : switching ? `${sw.state} ${sw.det_model} / ${sw.rec_model}: ${sw.message}`
                  : sw.state === "failed" ? `Switch failed: ${sw.message}`
                  : "Not applied yet."}
              </p>
            )}
          </CardContent>
        </Card>

        <Card className="gap-3 py-4">
          <CardContent className="flex flex-col gap-3 px-4">
            <div className="grid grid-cols-2 gap-3">
              <Stat k="Pages" v={total ? `${done} / ${total}` : done ? String(done) : "–"} />
              <Stat k="Pages / s" v={done && secs ? (done / secs).toFixed(1) : "–"} />
              <Stat k="Time" v={secs ? `${secs.toFixed(secs < 10 ? 2 : 1)} s` : "–"} />
              <Stat k="OCR pages" v={done ? String(ocrPages) : "–"} />
            </div>
            <Progress value={total ? (100 * done) / total : 0} className="h-1.5" />
            {msg.text && <p className={cn("text-xs", msg.err ? "text-lv-error" : "text-muted-foreground")}>{msg.text}</p>}
          </CardContent>
        </Card>
      </aside>

      <Card className="min-h-[70vh] gap-0 overflow-hidden py-0 lg:min-h-0">
        <div className="flex flex-wrap items-center gap-3 border-b px-3 py-2">
          <Tabs value={tab} onValueChange={(v) => setTab(v as Tab)}>
            <TabsList>
              <TabsTrigger value="preview">Preview</TabsTrigger>
              <TabsTrigger value="markdown">Markdown</TabsTrigger>
              <TabsTrigger value="json">JSON</TabsTrigger>
              {(images.size > 0 || tab === "images") && <TabsTrigger value="images">Images <Badge variant="secondary" className="ml-1 h-4 px-1 text-[10px]">{images.size}</Badge></TabsTrigger>}
            </TabsList>
          </Tabs>
          <div className="ml-auto flex items-center gap-4">
            <div className="flex items-center gap-2" title="Show the uploaded PDF beside the output">
              <Switch id="showpdf" checked={showPdf} onCheckedChange={setShowPdf} disabled={!file} />
              <Label htmlFor="showpdf" className="text-xs font-normal">PDF</Label>
            </div>
            <div className="flex items-center gap-2" title="Scroll the PDF and the output together, page by page">
              <Switch id="sync" checked={sync} onCheckedChange={setSync} disabled={!splitPdf || nativePdf} />
              <Label htmlFor="sync" className="text-xs font-normal">Sync scroll</Label>
            </div>
            <Separator orientation="vertical" className="h-5!" />
            <Button variant="ghost" size="sm" onClick={copy} disabled={!done || running}>
              <Copy /> Copy
            </Button>
            <Button variant="ghost" size="sm" onClick={download} disabled={!done || running}>
              <Download /> Download
            </Button>
          </div>
        </div>
        <div className={cn("grid min-h-0 flex-1", splitPdf ? "grid-cols-2" : "grid-cols-1")}>
          {splitPdf && (
            <div className="min-h-0 border-r">
              <PdfPane ref={pdf} file={file} onNative={setNativePdf} onScroll={() => syncFrom(pdf.current?.el ?? null)} />
            </div>
          )}
          <div ref={view} onScroll={() => syncFrom(view.current)} className="relative min-h-0 overflow-y-auto">
            {!done ? (
              <div className="flex h-full min-h-60 flex-col items-center justify-center gap-2 text-sm text-muted-foreground">
                {running ? <><Loader2 className="size-5 animate-spin" /> Waiting for the first page…</> : "Parsed pages appear here as they finish."}
              </div>
            ) : tab === "preview" ? (
              <div className="md px-6 py-5" dangerouslySetInnerHTML={{ __html: previewHtml }} />
            ) : tab === "markdown" ? (
              <div className="px-5 py-4 font-mono text-[13px] leading-relaxed whitespace-pre-wrap">
                {ordered.map((p, i) => (
                  <div key={p.page} data-page={p.page}>{pageMarkdown(p) + (i + 1 < ordered.length ? "\n\n" : "")}</div>
                ))}
              </div>
            ) : tab === "json" ? (
              <pre className="px-5 py-4 font-mono text-xs leading-relaxed whitespace-pre-wrap">{docJson(true)}</pre>
            ) : (
              <div className="grid grid-cols-[repeat(auto-fill,minmax(180px,1fr))] gap-3 p-4">
                {images.size === 0 && <p className="col-span-full text-sm text-muted-foreground">No images extracted (choose "Extract images" and parse again).</p>}
                {ordered.flatMap((p) =>
                  (p.images ?? []).map((im) => (
                    <figure key={im.file} data-page={p.page} className="overflow-hidden rounded-lg border bg-card">
                      <div className="flex h-36 items-center justify-center bg-muted/50 p-2">
                        <img src={images.get(im.file)} alt={im.kind} loading="lazy" className="max-h-full max-w-full object-contain" />
                      </div>
                      <figcaption className="flex items-center justify-between gap-2 px-2.5 py-1.5 text-xs text-muted-foreground">
                        <span>p{p.page + 1} · {im.kind} · {im.w}×{im.h}</span>
                        <a href={images.get(im.file)} download={im.file} className="text-foreground underline-offset-2 hover:underline">save</a>
                      </figcaption>
                    </figure>
                  )),
                )}
              </div>
            )}
          </div>
        </div>
      </Card>
    </div>
  );
}
