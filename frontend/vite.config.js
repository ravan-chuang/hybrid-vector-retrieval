import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig(() => {
  const target =
    process.env.VITE_SQLSERVER_PROXY_TARGET ||
    'http://127.0.0.1:8001'

  const proxy = Object.fromEntries(
    ['/search', '/documents', '/statistics'].map((path) => [
      path,
      {
        target,
        changeOrigin: true,
      },
    ]),
  )

  return {
    plugins: [react()],
    server: {
      proxy,
    },
    preview: {
      proxy,
    },
  }
})
