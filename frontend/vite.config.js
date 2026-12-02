import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/search': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
      },
      '/documents': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
      },
      '/statistics': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
      },
    },
  },
})
