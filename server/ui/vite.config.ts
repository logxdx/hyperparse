// hyperparse web UI: `npm run build` writes one self-contained dist/index.html, which CMake compiles into
// hyperparse_server (GET /ui). `npm run dev` serves it with hot reload and forwards the API to a running
// server (HP_API, default http://localhost:8091).
import http from "node:http";
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

const api = process.env.HP_API ?? "http://localhost:8091";
const proxied = ["/parse", "/models", "/logs", "/health", "/metrics", "/docs"];
// Keep-alive: the server answers /parse/stream with an empty body on a "Connection: close" request, which the
// proxy sends by default.
const agent = new http.Agent({ keepAlive: true });

export default defineConfig({
  plugins: [react(), tailwindcss(), viteSingleFile()],
  resolve: { alias: { "@": path.resolve(__dirname, "./src") } },
  server: { port: 5173, proxy: Object.fromEntries(proxied.map((p) => [p, { target: api, changeOrigin: true, agent }])) },
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 2000 },
});
