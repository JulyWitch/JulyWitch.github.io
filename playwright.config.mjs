import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: 'tests',
  // Some tests run their own builds, which share Astro's cache.
  workers: 1,
  reporter: 'list',
  use: { ...devices['Desktop Chrome'], baseURL: 'http://localhost:4400' },
  webServer: { command: 'node tests/serve.mjs', url: 'http://localhost:4400/', timeout: 180_000, reuseExistingServer: false },
});
