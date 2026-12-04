import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// keep the Host header (changeOrigin false) or Django's CSRF origin check fails
const api = { target: process.env.API_URL ?? "http://localhost:8000", changeOrigin: false };
export default defineConfig({
  plugins: [react()],
  preview: { port: 4173, proxy: { "/api": api, "/admin": api, "/django-static": api } },
  server: {
    port: 5173,
    proxy: { "/api": api, "/admin": api, "/django-static": api },
  },
});
