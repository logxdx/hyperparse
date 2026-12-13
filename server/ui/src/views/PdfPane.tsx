// The uploaded PDF beside the output: pdf.js from the CDN, pages drawn as they scroll into view; the browser's
// own viewer when pdf.js cannot load (offline), without scroll sync.
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";

const PDFJS = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.4.168/build/";
type PdfDoc = { numPages: number; getPage(n: number): Promise<PdfPage>; destroy(): void };
type PdfPage = {
  getViewport(o: { scale: number }): { width: number; height: number };
  render(o: object): { promise: Promise<void> };
};
let pdfjs: Promise<{ getDocument(o: object): { promise: Promise<PdfDoc> } }> | null = null;
function loadPdfjs() {
  if (!pdfjs)
    pdfjs = import(/* @vite-ignore */ PDFJS + "pdf.min.mjs").then((m) => {
      m.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.mjs";
      return m;
    });
  return pdfjs;
}

export interface PdfPaneHandle {
  el: HTMLDivElement | null;
}

export const PdfPane = forwardRef<PdfPaneHandle, { file: File | null; onNative: (native: boolean) => void; onScroll: () => void }>(
  function PdfPane({ file, onNative, onScroll }, ref) {
    const pane = useRef<HTMLDivElement>(null);
    const [state, setState] = useState<"empty" | "loading" | "pages" | "native">("empty");
    const [pages, setPages] = useState<{ w: number; h: number }[]>([]);
    const [url, setUrl] = useState<string | null>(null);
    const doc = useRef<PdfDoc | null>(null);
    useImperativeHandle(ref, () => ({ el: pane.current }), []);

    useEffect(() => {
      if (!file) return;
      let alive = true;
      let objectUrl: string | null = null;
      setState("loading");
      setPages([]);
      onNative(false);
      (async () => {
        try {
          const lib = await loadPdfjs();
          const d = await lib.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise;
          if (!alive) return d.destroy();
          doc.current = d;
          const sizes = [];
          for (let i = 1; i <= d.numPages; i++) {
            const vp = (await d.getPage(i)).getViewport({ scale: 1 });
            sizes.push({ w: vp.width, h: vp.height });
          }
          if (!alive) return;
          setPages(sizes);
          setState("pages");
        } catch {
          if (!alive) return;
          objectUrl = URL.createObjectURL(file);
          setUrl(objectUrl);
          setState("native");
          onNative(true);
        }
      })();
      return () => {
        alive = false;
        doc.current?.destroy();
        doc.current = null;
        if (objectUrl) URL.revokeObjectURL(objectUrl);
      };
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [file]);

    // Draw pages as they come near the viewport.
    useEffect(() => {
      if (state !== "pages" || !pane.current) return;
      const root = pane.current;
      const draw = async (box: HTMLElement) => {
        if (box.dataset.drawn || !doc.current) return;
        box.dataset.drawn = "1";
        try {
          const page = await doc.current.getPage(+box.dataset.page! + 1);
          const dpr = window.devicePixelRatio || 1;
          const base = page.getViewport({ scale: 1 });
          const vp = page.getViewport({ scale: Math.min(4, Math.max(0.5, ((box.clientWidth || 600) * dpr) / base.width)) });
          const c = document.createElement("canvas");
          c.width = Math.round(vp.width);
          c.height = Math.round(vp.height);
          await page.render({ canvasContext: c.getContext("2d"), viewport: vp }).promise;
          box.prepend(c);
        } catch {
          delete box.dataset.drawn;
        }
      };
      const obs = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && draw(e.target as HTMLElement)), {
        root,
        rootMargin: "800px 0px",
      });
      root.querySelectorAll<HTMLElement>(".pdfpage").forEach((b) => obs.observe(b));
      return () => obs.disconnect();
    }, [state, pages]);

    return (
      <div ref={pane} onScroll={onScroll} className="h-full overflow-y-auto bg-muted/40 p-3">
        {state === "loading" && <div className="p-8 text-center text-sm text-muted-foreground">Loading the preview…</div>}
        {state === "native" && url && (
          <div className="flex h-full flex-col gap-2">
            <p className="text-xs text-muted-foreground">The page preview needs pdf.js from the internet; showing the browser's viewer (no scroll sync).</p>
            <iframe src={url} title="PDF preview" className="min-h-0 flex-1 rounded-md border bg-white" />
          </div>
        )}
        {state === "pages" &&
          pages.map((p, i) => (
            <div
              key={i}
              data-page={i}
              className="pdfpage relative mb-3 overflow-hidden rounded-md border bg-white shadow-sm transition-shadow data-[current=true]:ring-2 data-[current=true]:ring-ring"
              style={{ aspectRatio: `${p.w} / ${p.h}` }}
            >
              <span className="absolute top-1.5 right-1.5 rounded bg-black/55 px-1.5 text-[10px] font-medium text-white">{i + 1}</span>
            </div>
          ))}
      </div>
    );
  },
);
