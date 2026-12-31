import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  base: '/OceanIQ/', // the GitHub Pages path, capitals matter
  plugins: [react()],
  test: { environment: 'jsdom' },
})
