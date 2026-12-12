import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { expect, test } from '@playwright/test'

/**
 * Create a minimal valid grayscale thoracic-phantom PNG in memory (no medical images committed).
 */
function createSyntheticPhantomPng(width: number, height: number): Buffer {
  const rowStride = 1 + width
  const raw = Buffer.alloc(rowStride * height)
  for (let y = 0; y < height; y += 1) {
    const rowStart = y * rowStride
    raw[rowStart] = 0 // filter type 0
    for (let x = 0; x < width; x += 1) {
      const nx = (x - width / 2) / (width / 2)
      const ny = (y - height / 2) / (height / 2)
      const torso = (nx / 0.85) ** 2 + (ny / 0.9) ** 2 <= 1
      const leftLung = ((nx + 0.32) / 0.25) ** 2 + (ny / 0.52) ** 2 <= 1
      const rightLung = ((nx - 0.32) / 0.25) ** 2 + (ny / 0.52) ** 2 <= 1
      let val = 25
      if (torso) val = Math.round(145 + 35 * Math.sin(ny * 8))
      if (leftLung || rightLung) val = 65
      if (torso && Math.abs(nx) < 0.1) val = 210
      raw[rowStart + 1 + x] = Math.max(0, Math.min(255, val))
    }
  }

  const crc32 = (buf: Buffer): number => {
    let crc = 0xffffffff
    for (const byte of buf) {
      crc ^= byte
      for (let bit = 0; bit < 8; bit += 1) {
        crc = crc & 1 ? (crc >>> 1) ^ 0xedb88320 : crc >>> 1
      }
    }
    return (crc ^ 0xffffffff) >>> 0
  }

  const chunk = (type: string, data: Buffer): Buffer => {
    const len = Buffer.alloc(4)
    len.writeUInt32BE(data.length, 0)
    const typeBuf = Buffer.from(type, 'ascii')
    const crcBuf = Buffer.alloc(4)
    crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0)
    return Buffer.concat([len, typeBuf, data, crcBuf])
  }

  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(width, 0)
  ihdr.writeUInt32BE(height, 4)
  ihdr[8] = 8 // bit depth
  ihdr[9] = 0 // grayscale
  ihdr[10] = 0
  ihdr[11] = 0
  ihdr[12] = 0

  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])
  return Buffer.concat([
    signature,
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ])
}

const E2E_EMAIL = process.env.E2E_USER_EMAIL || ''
const E2E_PASSWORD = process.env.E2E_USER_PASSWORD || ''
const API_BASE = process.env.E2E_API_BASE_URL || 'http://127.0.0.1:8001'

test.describe('Chest X-ray Intelligence Platform — Full Clinical E2E Workflow', () => {
  test.setTimeout(120_000)

  test('executes TEST 1 through TEST 10 cleanly with zero console or 5xx network errors', async ({
    browser,
    page,
    request,
  }, testInfo) => {
    expect(E2E_EMAIL).toBeTruthy()
    expect(E2E_PASSWORD).toBeTruthy()

    const consoleErrors: string[] = []
    const pageErrors: string[] = []
    const serverErrors: string[] = []
    let allowExpectedInvalidUpload400 = false
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const text = msg.text()
        if (
          allowExpectedInvalidUpload400 &&
          text.includes('400 (Bad Request)')
        ) {
          return
        }
        consoleErrors.push(text)
      }
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })
    page.on('response', (resp) => {
      if (resp.status() >= 500) {
        serverErrors.push(`${resp.status()} ${resp.url()}`)
      }
    })

    // Prepare temporary synthetic phantom & invalid files under test-results
    const artifactDir = testInfo.outputPath('fixtures')
    fs.mkdirSync(artifactDir, { recursive: true })
    const validPngPath = path.join(artifactDir, 'synthetic_phantom_280x240.png')
    const invalidPngPath = path.join(artifactDir, 'spoofed_invalid.png')
    fs.writeFileSync(validPngPath, createSyntheticPhantomPng(280, 240))
    fs.writeFileSync(invalidPngPath, 'NOT_A_REAL_PNG_CONTENT')

    // =========================================================================
    // TEST 1 — Authentication & Protected Route Enforcement
    // =========================================================================
    const unauthContext = await browser.newContext()
    const unauthPage = await unauthContext.newPage()
    await unauthPage.goto('/patients')
    await expect(unauthPage).toHaveURL(/\/login/)
    await unauthContext.close()

    await page.goto('/')
    await expect(page).toHaveURL(/\/login/)
    await page.getByTestId('login-email').fill(E2E_EMAIL)
    await page.getByTestId('login-password').fill(E2E_PASSWORD)
    await page.getByTestId('login-submit').click()

    await expect(page).toHaveURL(/\/dashboard/)
    await expect(page.getByText('Clinical Decision Support Dashboard')).toBeVisible()
    await expect(page.getByTestId('primary-model-card')).toContainText('Integration Test Mode')

    // =========================================================================
    // TEST 2 — Patient Management (Register, Search, Details)
    // =========================================================================
    await page.getByRole('link', { name: 'Register Patient' }).first().click()
    await expect(page).toHaveURL(/\/patients\/new/)

    const mrn1 = `SYN-E2E-${Date.now().toString().slice(-6)}`
    await page.getByTestId('patient-mrn').fill(mrn1)
    await page.getByTestId('patient-full-name').fill('Synthetic E2E Patient Alpha')
    await page.getByTestId('patient-dob').fill('1982-08-19')
    await page.getByTestId('patient-sex').selectOption('F')
    await page.getByTestId('patient-notes').fill('Synthetic E2E patient record.')
    await page.getByTestId('patient-register-submit').click()

    await expect(page).toHaveURL(/\/patients\/[0-9a-f-]+$/)
    await expect(page.getByTestId('patient-details-name')).toHaveText('Synthetic E2E Patient Alpha')
    const patient1Url = page.url()
    const patient1Id = patient1Url.split('/').pop() || ''

    // Search on Patients list
    await page.getByRole('navigation').getByRole('link', { name: 'Patients', exact: true }).click()
    await expect(page).toHaveURL(/\/patients$/)
    await page.getByTestId('patient-search-input').fill(mrn1)
    await page.getByTestId('patient-search-submit').click()
    await expect(page.getByTestId(`patient-row-${mrn1}`)).toBeVisible()
    await page.getByTestId(`patient-row-${mrn1}`).getByRole('link', { name: 'Details' }).click()
    await expect(page.getByTestId('patient-details-name')).toHaveText('Synthetic E2E Patient Alpha')

    // =========================================================================
    // TEST 3 — Image Upload (Invalid file rejection + Valid preview & upload)
    // =========================================================================
    await page.getByTestId('patient-upload-xray-link').click()
    await expect(page).toHaveURL(new RegExp(`/upload\\?patientId=${patient1Id}`))

    // Invalid spoofed PNG rejected by backend image decoder
    allowExpectedInvalidUpload400 = true
    await page.getByTestId('xray-file-input').setInputFiles(invalidPngPath)
    await page.getByTestId('upload-submit-button').click()
    await expect(page.getByTestId('upload-error')).toBeVisible()
    allowExpectedInvalidUpload400 = false

    // Valid synthetic phantom PNG accepted with preview
    await page.getByTestId('xray-file-input').setInputFiles(validPngPath)
    await expect(page.getByTestId('upload-image-preview')).toBeVisible()
    await page.getByTestId('clinical-indication').fill('E2E synthetic thoracic screening')
    await page.getByTestId('upload-submit-button').click()
    await expect(page.getByTestId('upload-success-banner')).toBeVisible()

    // =========================================================================
    // TEST 4 — AI Inference
    // =========================================================================
    await page.getByTestId('start-analysis-button').click()
    await expect(page).toHaveURL(/\/predictions\/[0-9a-f-]+$/)
    await expect(page.getByTestId('prediction-status-badge')).toHaveText('COMPLETED')
    await expect(page.getByTestId('prediction-model-version')).toHaveText('densenet121-test-double-v1')
    await expect(page.getByTestId('test-mode-warning-banner')).toBeVisible()
    await expect(page.getByTestId('prediction-results-table')).toContainText('Cardiomegaly')
    await expect(page.getByTestId('prediction-results-table')).toContainText('Pneumonia')

    // =========================================================================
    // TEST 5 — Explainability (Grad-CAM)
    // =========================================================================
    await page.getByTestId('gradcam-disease-select').selectOption('Cardiomegaly')
    await page.getByTestId('generate-gradcam-button').click()

    await expect(page.getByTestId('gradcam-selected-class')).toHaveText('Cardiomegaly')
    await expect(page.getByTestId('gradcam-section')).toContainText('280 x 240 px')

    const origImg = page.getByTestId('gradcam-original-image')
    const heatImg = page.getByTestId('gradcam-heatmap-image')
    const overlayImg = page.getByTestId('gradcam-overlay-image')
    await expect(origImg).toBeVisible()
    await expect(heatImg).toBeVisible()
    await expect(overlayImg).toBeVisible()

    // Verify all 3 rendered images actually decoded cleanly with non-zero dimensions
    for (const loc of [origImg, heatImg, overlayImg]) {
      await expect
        .poll(async () =>
          loc.evaluate((el: HTMLImageElement) => ({
            complete: el.complete,
            naturalWidth: el.naturalWidth,
            naturalHeight: el.naturalHeight,
          })),
        )
        .toEqual({ complete: true, naturalWidth: 280, naturalHeight: 240 })
    }

    // Verify dedicated Explainability route displays persisted Grad-CAM artifacts too
    await page.getByTestId('open-explainability-page-link').click()
    await expect(page).toHaveURL(/\/predictions\/[0-9a-f-]+\/explainability$/)
    await expect(page.getByTestId('gradcam-selected-class')).toHaveText('Cardiomegaly')
    await page.getByRole('link', { name: 'Back to Prediction Results' }).click()
    await expect(page).toHaveURL(/\/predictions\/[0-9a-f-]+$/)

    // =========================================================================
    // TEST 6 — Structured Report Generation & Editing
    // =========================================================================
    await page.getByTestId('generate-report-button').click()
    await expect(page).toHaveURL(/\/reports\/[0-9a-f-]+$/)
    await expect(page.getByTestId('ai-draft-badge')).toBeVisible()
    await expect(page.getByTestId('ai-draft-impression')).toContainText('densenet121-test-double-v1')

    await page
      .getByTestId('professional-observations-input')
      .fill('E2E verified observation: synthetic phantom contour reviewed.')
    await page.getByTestId('save-report-button').click()
    await expect(page.getByTestId('report-success-banner')).toBeVisible()

    await page.reload()
    await expect(page.getByTestId('professional-observations-input')).toHaveValue(
      'E2E verified observation: synthetic phantom contour reviewed.',
    )

    // =========================================================================
    // TEST 7 — Professional Review (Approve + separate Reject record)
    // =========================================================================
    await page.getByTestId('review-comments-input').fill('Approved in Playwright E2E.')
    await page.getByTestId('approve-report-button').click()
    await expect(page.getByTestId('review-status-badge').first()).toHaveText('APPROVED')
    await expect(page.getByTestId('review-history-list')).toContainText(E2E_EMAIL)
    await expect(page.getByTestId('review-history-list')).toContainText('Reviewed:')

    // Create second patient + reject flow
    await page.getByRole('link', { name: 'Register Patient' }).first().click()
    const mrn2 = `SYN-E2E-R-${Date.now().toString().slice(-6)}`
    await page.getByTestId('patient-mrn').fill(mrn2)
    await page.getByTestId('patient-full-name').fill('Synthetic E2E Patient Beta')
    await page.getByTestId('patient-dob').fill('1991-01-10')
    await page.getByTestId('patient-register-submit').click()
    await expect(page).toHaveURL(/\/patients\/[0-9a-f-]+$/)

    await page.getByTestId('patient-upload-xray-link').click()
    await page.getByTestId('xray-file-input').setInputFiles(validPngPath)
    await page.getByTestId('upload-submit-button').click()
    await expect(page.getByTestId('upload-success-banner')).toBeVisible()
    await page.getByTestId('start-analysis-button').click()
    await expect(page.getByTestId('prediction-status-badge')).toHaveText('COMPLETED')
    await page.getByTestId('generate-report-button').click()
    await expect(page).toHaveURL(/\/reports\/[0-9a-f-]+$/)
    await page.getByTestId('review-comments-input').fill('Rejected for re-acquisition in E2E.')
    await page.getByTestId('reject-report-button').click()
    await expect(page.getByTestId('review-status-badge').first()).toHaveText('REJECTED')

    // =========================================================================
    // TEST 8 — Patient History Isolation & Completeness
    // =========================================================================
    await page.goto(`/patients/${patient1Id}`)
    await page.getByTestId('view-patient-history-link').click()
    await expect(page).toHaveURL(new RegExp(`/patients/${patient1Id}/history`))
    await expect(page.getByTestId('patient-history-list')).toContainText('synthetic_phantom_280x240.png')
    await expect(page.getByTestId('patient-history-list')).toContainText('densenet121-test-double-v1')
    await expect(page.getByTestId('patient-history-list')).toContainText('APPROVED')
    await expect(page.getByTestId('patient-history-list')).not.toContainText('Synthetic E2E Patient Beta')

    // =========================================================================
    // TEST 9 — Dashboard Live Database Data & Navigation
    // =========================================================================
    await page.getByRole('navigation').getByRole('link', { name: 'Dashboard' }).click()
    await expect(page).toHaveURL(/\/dashboard/)
    const totalPatientsText = await page.getByTestId('stat-total-patients').textContent()
    const analyzedImagesText = await page.getByTestId('stat-analyzed-images').textContent()
    expect(Number(totalPatientsText)).toBeGreaterThanOrEqual(2)
    expect(Number(analyzedImagesText)).toBeGreaterThanOrEqual(2)
    await expect(page.locator('[data-testid="recent-prediction-row"]').first()).toBeVisible()

    // Verify Profile & Not-Found pages
    await page.getByRole('navigation').getByRole('link', { name: 'Profile' }).click()
    await expect(page).toHaveURL(/\/profile/)
    await expect(page.getByRole('main').getByText(E2E_EMAIL)).toBeVisible()

    await page.goto('/nonexistent-clinical-route')
    await expect(page.getByText('404 — Page Not Found')).toBeVisible()
    await page.getByRole('link', { name: 'Return to Dashboard' }).click()
    await expect(page).toHaveURL(/\/dashboard/)

    // =========================================================================
    // TEST 10 — Logout & Access Control Enforcement
    // =========================================================================
    await page.getByTestId('logout-button').click()
    await expect(page).toHaveURL(/\/login/)

    await page.goto('/dashboard')
    await expect(page).toHaveURL(/\/login/)
    await page.goto(`/patients/${patient1Id}`)
    await expect(page).toHaveURL(/\/login/)

    // Verify backend protected endpoints reject unauthenticated / invalid tokens
    const noTokenRes = await request.get(`${API_BASE}/api/v1/patients`)
    expect(noTokenRes.status()).toBe(401)
    const badTokenRes = await request.get(`${API_BASE}/api/v1/auth/me`, {
      headers: { Authorization: 'Bearer invalid.jwt.token' },
    })
    expect(badTokenRes.status()).toBe(401)

    expect(pageErrors, `Uncaught page errors: ${pageErrors.join(' | ')}`).toEqual([])
    expect(consoleErrors, `Browser console errors: ${consoleErrors.join(' | ')}`).toEqual([])
    expect(serverErrors, `Server 5xx errors: ${serverErrors.join(' | ')}`).toEqual([])
  })
})
