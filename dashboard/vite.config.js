import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { resolve } from 'path'

// Three separate dashboard applications in one project: each gets its own HTML entry and its own bundle.
//   /final/ Final research evaluation  (the frozen P17 312-configuration experiment; the examiner-facing
//                                       research surface, reading only /api/evaluation/final[/run])
//   /main/  Main system dashboard      (operational demonstration of the detection system, plus the
//                                       historical stored-run views over the superseded P5/M8 experiment)
//   /eval/  Historical evaluation      (superseded architecture: P5/M8 pooled metrics)
// All read the same read-only API; /api is proxied to the FastAPI adapter in development.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true } } },
  build: {
    outDir: 'dist',
    rollupOptions: {
      input: {
        launcher: resolve(__dirname, 'index.html'),
        final: resolve(__dirname, 'final.html'),
        main: resolve(__dirname, 'main.html'),
        evaluation: resolve(__dirname, 'eval.html'),
      },
    },
  },
})
