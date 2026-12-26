import path from 'node:path'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Dev proxy target is configurable so the daemon can listen on a non-default port.
const daemonUrl = process.env.LITEARM_DAEMON_URL || 'http://127.0.0.1:8765'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(import.meta.dirname, './src'),
    },
  },
  server: {
    proxy: {
      '/ws': { target: daemonUrl, ws: true },
      '/api': { target: daemonUrl },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
