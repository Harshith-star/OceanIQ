import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  base: './', // relative links, so it works under any GitHub Pages path
  plugins: [react()],
  test: { environment: 'jsdom' },
})
