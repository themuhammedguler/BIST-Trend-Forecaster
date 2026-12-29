import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:8002",
      "/health": "http://localhost:8002",
      "/predict": "http://localhost:8002",
      "/drift": "http://localhost:8002",
      "/metrics": "http://localhost:8002",
      "/favicon.ico": "http://localhost:8002",
      "/brand": "http://localhost:8002"
    }
  },
  test: {
    environment: "jsdom",
    globals: true
  }
});
