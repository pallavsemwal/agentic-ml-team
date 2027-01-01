import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The app is built into dist/, which `mlteam ui` serves. Nothing is loaded from elsewhere.
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 4000, reportCompressedSize: false },
  worker: { format: "es" },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: "./src/test/setup.ts",
    css: false,
    // One at a time: the PC that this is built on has little memory.
    maxWorkers: 1,
  },
});
