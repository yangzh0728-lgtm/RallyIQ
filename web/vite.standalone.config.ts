import { defineConfig } from "vite";

// Builds the technique demos as one IIFE script, inlined into a single offline HTML page by
// scripts/build_technique_demos.mjs (docs/technique-demos/index.html).
export default defineConfig({
  build: {
    outDir: "dist-standalone",
    emptyOutDir: true,
    lib: { entry: "src/standalone/techniques.ts", name: "RallyIQTechniques", formats: ["iife"], fileName: () => "techniques.js" },
  },
});
