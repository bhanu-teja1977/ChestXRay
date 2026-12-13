import { defineConfig, devices } from '@playwright/test'

export default defineConfig({
  testDir: './e2e-strict',
  outputDir: './test-results-strict',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  preserveOutput: 'always',
  reporter: [
    ['list'],
    ['html', { outputFolder: 'playwright-report-strict', open: 'never' }],
  ],
  use: {
    baseURL: process.env.E2E_BASE_URL || 'http://127.0.0.1:5175',
    trace: 'on',
    screenshot: 'on',
    actionTimeout: 20_000,
    navigationTimeout: 30_000,
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
  ],
})
