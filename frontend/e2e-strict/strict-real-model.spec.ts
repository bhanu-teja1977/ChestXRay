import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { expect, test } from '@playwright/test'

const EXPECTED_CHECKPOINT_SHA256 =
  '49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8'
const EXPECTED_MODEL_VERSION = 'densenet121-cxr-v2.1.0-full-unweighted'
const CANONICAL_CHEXPERT_LABELS = [
  'No Finding',
  'Enlarged Cardiomediastinum',
  'Cardiomegaly',
  'Lung Opacity',
  'Lung Lesion',
  'Edema',
  'Consolidation',
  'Pneumonia',
  'Atelectasis',
  'Pneumothorax',
  'Pleural Effusion',
  'Pleural Other',
  'Fracture',
  'Support Devices',
] as const

const REPO_ROOT = path.resolve(process.cwd(), '..')
const CHECKPOINT_PATH = path.join(
  REPO_ROOT,
  'backend',
  'ml',
  'checkpoints',
  'densenet121_full_unweighted.pt',
)
const SAMPLE_XRAY_PATH = path.join(
  REPO_ROOT,
  'datasets',
  'CheXpert-v1.0-small',
  'valid',
  'patient64541',
  'study1',
  'view1_frontal.jpg',
)

const E2E_EMAIL = process.env.E2E_USER_EMAIL || ''
const E2E_PASSWORD = process.env.E2E_USER_PASSWORD || ''
const API_BASE = process.env.E2E_API_BASE_URL || 'http://127.0.0.1:8002'

function computeSha256(filePath: string): string {
  const hash = createHash('sha256')
  hash.update(fs.readFileSync(filePath))
  return hash.digest('hex').toUpperCase()
}

function isBenignBrowserNoise(text: string): boolean {
  const lower = text.toLowerCase()
  return lower.includes('favicon.ico')
}

test.describe('Chest X-ray Intelligence Platform — Strict Real DenseNet-121 E2E', () => {
  test.setTimeout(180_000)

  test('verifies strict real-model inference, Grad-CAM, report, and history workflow', async ({
    browser,
    page,
    request,
  }, testInfo) => {
    expect(E2E_EMAIL).toBeTruthy()
    expect(E2E_PASSWORD).toBeTruthy()
    expect(fs.existsSync(CHECKPOINT_PATH)).toBe(true)
    expect(fs.existsSync(SAMPLE_XRAY_PATH)).toBe(true)

    const initialSha256 = computeSha256(CHECKPOINT_PATH)
    expect(initialSha256).toBe(EXPECTED_CHECKPOINT_SHA256)

    const evidenceDir = testInfo.outputPath('evidence')
    fs.mkdirSync(evidenceDir, { recursive: true })

    const consoleErrors: string[] = []
    const pageErrors: string[] = []
    const failedNetworkRequests: string[] = []
    const ignoredBrowserNoise: string[] = []

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const text = msg.text()
        if (isBenignBrowserNoise(text)) {
          ignoredBrowserNoise.push(`console.error: ${text}`)
          return
        }
        consoleErrors.push(text)
      }
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })
    page.on('requestfailed', (req) => {
      const url = req.url()
      if (isBenignBrowserNoise(url)) {
        ignoredBrowserNoise.push(`requestfailed: ${url}`)
        return
      }
      failedNetworkRequests.push(`requestfailed ${req.method()} ${url}: ${req.failure()?.errorText || 'unknown'}`)
    })
    page.on('response', (resp) => {
      if (resp.status() >= 400) {
        const url = resp.url()
        if (isBenignBrowserNoise(url)) {
          ignoredBrowserNoise.push(`http_${resp.status()}: ${url}`)
          return
        }
        failedNetworkRequests.push(`HTTP ${resp.status()} ${resp.request().method()} ${url}`)
      }
    })

    // 0. Verify backend /api/v1/health before browser actions
    const healthRes = await request.get(`${API_BASE}/api/v1/health`)
    expect(healthRes.status()).toBe(200)
    const healthJson = await healthRes.json()
    expect(healthJson.status).toBe('ok')
    expect(healthJson.database).toBe('connected')
    expect(healthJson.model_runtime_mode).toBe('strict')
    expect(healthJson.inference_available).toBe(true)
    expect(healthJson.is_trained_model).toBe(true)

    // 1. Unauthenticated access enforcement + Real Login UI
    const unauthContext = await browser.newContext()
    const unauthPage = await unauthContext.newPage()
    await unauthPage.goto('/patients')
    await expect(unauthPage).toHaveURL(/\/login/)
    await unauthContext.close()

    await page.goto('/')
    await expect(page).toHaveURL(/\/login/)
    await page.getByTestId('login-email').fill(E2E_EMAIL)
    await page.getByTestId('login-password').fill(E2E_PASSWORD)

    const [loginApiRes, modelStatusRes] = await Promise.all([
      page.waitForResponse(
        (res) => res.url().includes('/api/v1/auth/login') && res.request().method() === 'POST',
      ),
      page.waitForResponse(
        (res) =>
          res.url().includes('/api/v1/dashboard/summary') && res.request().method() === 'GET',
      ),
      page.getByTestId('login-submit').click(),
    ])
    expect(loginApiRes.status()).toBe(200)
    expect(modelStatusRes.status()).toBe(200)
    const dashJson = await modelStatusRes.json()
    expect(dashJson.primary_model_status.architecture).toBe('densenet121')
    expect(dashJson.primary_model_status.model_version).toBe(EXPECTED_MODEL_VERSION)
    expect(dashJson.primary_model_status.runtime_mode).toBe('strict')
    expect(dashJson.primary_model_status.is_trained).toBe(true)
    expect(dashJson.primary_model_status.is_mock_or_test_mode).toBe(false)
    expect(dashJson.primary_model_status.labels).toEqual([...CANONICAL_CHEXPERT_LABELS])

    await expect(page).toHaveURL(/\/dashboard/)
    await expect(page.getByText('Clinical Decision Support Dashboard')).toBeVisible()
    const primaryCard = page.getByTestId('primary-model-card')
    await expect(primaryCard).toContainText('Trained Ready')
    await expect(primaryCard).toContainText(EXPECTED_MODEL_VERSION)
    await expect(primaryCard).not.toContainText('Integration Test Mode')
    await page.screenshot({
      path: path.join(evidenceDir, '01-dashboard-strict-ready.png'),
      fullPage: true,
    })

    // 2. Register isolated synthetic patient
    await page.getByRole('link', { name: 'Register Patient' }).first().click()
    await expect(page).toHaveURL(/\/patients\/new/)

    const syntheticMrn = `SYN-STRICT-${Date.now().toString().slice(-6)}`
    await page.getByTestId('patient-mrn').fill(syntheticMrn)
    await page.getByTestId('patient-full-name').fill('Synthetic Strict Verification Patient')
    await page.getByTestId('patient-dob').fill('1978-05-14')
    await page.getByTestId('patient-sex').selectOption('M')
    await page
      .getByTestId('patient-notes')
      .fill('Isolated strict-mode CheXpert verification record (non-clinical).')
    await page.getByTestId('patient-register-submit').click()

    await expect(page).toHaveURL(/\/patients\/[0-9a-f-]+$/)
    await expect(page.getByTestId('patient-details-name')).toHaveText(
      'Synthetic Strict Verification Patient',
    )
    const patientUrl = page.url()
    const patientId = patientUrl.split('/').pop() || ''

    // 3. Upload real frontal chest X-ray (view1_frontal.jpg, 390x320)
    await page.getByTestId('patient-upload-xray-link').click()
    await expect(page).toHaveURL(new RegExp(`/upload\\?patientId=${patientId}`))
    await expect(page.getByText('AI Inference Currently Unavailable')).toHaveCount(0)
    await expect(page.getByText('Integration Test Mode Active')).toHaveCount(0)

    await page.locator('#view-position').selectOption('AP')
    await page
      .getByTestId('clinical-indication')
      .fill('Strict real DenseNet-121 verification (research prototype check)')
    await page.getByTestId('xray-file-input').setInputFiles(SAMPLE_XRAY_PATH)
    await expect(page.getByTestId('upload-image-preview')).toBeVisible()

    const [uploadApiRes] = await Promise.all([
      page.waitForResponse(
        (res) => res.url().includes('/api/v1/xrays/upload') && res.request().method() === 'POST',
      ),
      page.getByTestId('upload-submit-button').click(),
    ])
    expect(uploadApiRes.status()).toBe(201)
    const uploadJson = await uploadApiRes.json()
    expect(uploadJson.original_filename).toBe('view1_frontal.jpg')
    expect(uploadJson.file_format).toBe('JPEG')
    expect(uploadJson.width).toBe(390)
    expect(uploadJson.height).toBe(320)

    await expect(page.getByTestId('upload-success-banner')).toBeVisible()
    await expect(page.getByTestId('upload-success-banner')).toContainText('390x320 px')
    await page.screenshot({
      path: path.join(evidenceDir, '02-xray-uploaded.png'),
      fullPage: true,
    })

    // 4. Trigger real DenseNet-121 inference & validate 14 finite CheXpert probabilities
    const [predCreateRes] = await Promise.all([
      page.waitForResponse(
        (res) => res.url().endsWith('/api/v1/predictions') && res.request().method() === 'POST',
        { timeout: 60_000 },
      ),
      page.getByTestId('start-analysis-button').click(),
    ])
    expect(predCreateRes.status()).toBe(201)
    const createdPred = await predCreateRes.json()
    expect(createdPred.status).toBe('COMPLETED')
    expect(createdPred.model_version).toBe(EXPECTED_MODEL_VERSION)
    expect(createdPred.runtime_mode).toBe('strict')
    expect(createdPred.is_trained_model).toBe(true)
    expect(createdPred.is_mock_or_test_mode).toBe(false)
    expect(Array.isArray(createdPred.results)).toBe(true)
    expect(createdPred.results.length).toBe(14)

    const returnedLabels = createdPred.results.map(
      (r: { disease_label: string }) => r.disease_label,
    )
    expect(new Set(returnedLabels)).toEqual(new Set(CANONICAL_CHEXPERT_LABELS))
    for (const item of createdPred.results as Array<{
      disease_label: string
      probability: number
      threshold: number
      is_positive: boolean
      rank: number
    }>) {
      expect(Number.isFinite(item.probability)).toBe(true)
      expect(item.probability).toBeGreaterThanOrEqual(0)
      expect(item.probability).toBeLessThanOrEqual(1)
      expect(item.threshold).toBeGreaterThan(0)
      expect(item.threshold).toBeLessThan(1)
      expect(item.is_positive).toBe(item.probability >= item.threshold)
    }

    await expect(page).toHaveURL(/\/predictions\/[0-9a-f-]+$/, { timeout: 30_000 })
    await expect(page.getByTestId('prediction-status-badge')).toHaveText('COMPLETED')
    await expect(page.getByTestId('prediction-model-version')).toHaveText(EXPECTED_MODEL_VERSION)
    await expect(page.getByTestId('test-mode-warning-banner')).toHaveCount(0)

    const rows = page.locator('[data-testid="prediction-results-table"] tbody tr')
    await expect(rows).toHaveCount(14)
    for (const label of CANONICAL_CHEXPERT_LABELS) {
      const rowText = await page.getByTestId(`disease-row-${label}`).innerText()
      expect(rowText).toMatch(/\d+\.\d%/)
    }
    await page.screenshot({
      path: path.join(evidenceDir, '03-prediction-14-classes.png'),
      fullPage: true,
    })

    // 5. Generate real Grad-CAM heatmap & overlay
    const topDisease = createdPred.results[0].disease_label as string
    await page.getByTestId('gradcam-disease-select').selectOption(topDisease)

    const [gradcamRes] = await Promise.all([
      page.waitForResponse(
        (res) =>
          res.url().includes('/explanations') && res.request().method() === 'POST',
        { timeout: 60_000 },
      ),
      page.getByTestId('generate-gradcam-button').click(),
    ])
    expect(gradcamRes.status()).toBe(201)
    const camJson = await gradcamRes.json()
    expect(camJson.disease_label).toBe(topDisease)
    expect(camJson.method).toBe('Grad-CAM')
    expect(camJson.target_layer).toBe('features.norm5_post_relu')
    expect(camJson.heatmap_width).toBe(390)
    expect(camJson.heatmap_height).toBe(320)
    expect(camJson.is_test_artifact).toBe(false)

    await expect(page.getByTestId('gradcam-selected-class')).toHaveText(topDisease)
    await expect(page.getByTestId('gradcam-section')).toContainText('features.norm5_post_relu')
    await expect(page.getByTestId('gradcam-section')).toContainText('390 x 320 px')
    await expect(page.getByTestId('test-mode-warning-banner')).toHaveCount(0)

    const origImg = page.getByTestId('gradcam-original-image')
    const heatImg = page.getByTestId('gradcam-heatmap-image')
    const overlayImg = page.getByTestId('gradcam-overlay-image')
    await expect(origImg).toBeVisible()
    await expect(heatImg).toBeVisible()
    await expect(overlayImg).toBeVisible()

    for (const loc of [origImg, heatImg, overlayImg]) {
      await expect
        .poll(
          async () =>
            loc.evaluate((el: HTMLImageElement) => ({
              complete: el.complete,
              naturalWidth: el.naturalWidth,
              naturalHeight: el.naturalHeight,
            })),
          { timeout: 30_000 },
        )
        .toEqual({ complete: true, naturalWidth: 390, naturalHeight: 320 })
    }
    await page.screenshot({
      path: path.join(evidenceDir, '04-gradcam-overlay.png'),
      fullPage: true,
    })

    // 6. Structured Report Generation, Saving & Approval
    const [reportCreateRes] = await Promise.all([
      page.waitForResponse(
        (res) => res.url().includes('/reports') && res.request().method() === 'POST',
        { timeout: 30_000 },
      ),
      page.getByTestId('generate-report-button').click(),
    ])
    expect(reportCreateRes.status()).toBe(201)
    const reportJson = await reportCreateRes.json()
    expect(reportJson.model_version).toBe(EXPECTED_MODEL_VERSION)
    expect(reportJson.is_ai_generated_draft).toBe(true)
    expect(reportJson.is_test_artifact).toBe(false)
    expect(reportJson.predicted_findings.length).toBe(14)
    expect(reportJson.explainability_references.length).toBeGreaterThanOrEqual(1)

    await expect(page).toHaveURL(/\/reports\/[0-9a-f-]+$/)
    await expect(page.getByTestId('ai-draft-badge')).toBeVisible()
    await expect(page.getByTestId('ai-draft-impression')).toContainText(EXPECTED_MODEL_VERSION)
    await expect(page.getByTestId('test-mode-warning-banner')).toHaveCount(0)

    const obsText = 'Strict real-model E2E verification observation (non-clinical audit).'
    await page.getByTestId('professional-observations-input').fill(obsText)
    await page.getByTestId('save-report-button').click()
    await expect(page.getByTestId('report-success-banner')).toBeVisible()

    await page
      .getByTestId('review-comments-input')
      .fill('Approved during automated strict real-model E2E audit.')
    await page.getByTestId('approve-report-button').click()
    await expect(page.getByTestId('review-status-badge').first()).toHaveText('APPROVED')
    await expect(page.getByTestId('review-history-list')).toContainText(E2E_EMAIL)

    await page.reload()
    await expect(page.getByTestId('review-status-badge').first()).toHaveText('APPROVED')
    await page.screenshot({
      path: path.join(evidenceDir, '05-structured-report-approved.png'),
      fullPage: true,
    })

    // 7. Verify Patient History
    await page.goto(`/patients/${patientId}`)
    const [histApiRes] = await Promise.all([
      page.waitForResponse(
        (res) =>
          res.url().includes(`/api/v1/patients/${patientId}/history`) &&
          res.request().method() === 'GET',
      ),
      page.getByTestId('view-patient-history-link').click(),
    ])
    expect(histApiRes.status()).toBe(200)
    const histJson = await histApiRes.json()
    expect(histJson.total_xrays).toBe(1)
    expect(histJson.total_predictions).toBe(1)
    expect(histJson.total_reports).toBe(1)
    expect(histJson.entries[0].explanations.length).toBe(1)

    await expect(page).toHaveURL(new RegExp(`/patients/${patientId}/history`))
    const histList = page.getByTestId('patient-history-list')
    await expect(histList).toContainText('view1_frontal.jpg')
    await expect(histList).toContainText(EXPECTED_MODEL_VERSION)
    await expect(histList).toContainText('APPROVED')
    await expect(histList).not.toContainText('TEST DOUBLE')
    await page.screenshot({
      path: path.join(evidenceDir, '06-patient-history.png'),
      fullPage: true,
    })

    // 8. Logout & Verify Protection + Post-Run Checkpoint Integrity
    await page.getByTestId('logout-button').click()
    await expect(page).toHaveURL(/\/login/)
    await page.goto(`/patients/${patientId}/history`)
    await expect(page).toHaveURL(/\/login/)

    const finalSha256 = computeSha256(CHECKPOINT_PATH)
    expect(finalSha256).toBe(EXPECTED_CHECKPOINT_SHA256)

    const summaryEvidence = {
      model_version: createdPred.model_version,
      runtime_mode: createdPred.runtime_mode,
      inference_time_ms: createdPred.inference_time_ms,
      checkpoint_sha256_before: initialSha256,
      checkpoint_sha256_after: finalSha256,
      top_disease: topDisease,
      prediction_scores: createdPred.results,
      ignored_browser_noise: ignoredBrowserNoise,
      note: 'Automated software/ML pipeline verification using intermediate CheXpert research checkpoint; not clinical validation.',
    }
    fs.writeFileSync(
      path.join(evidenceDir, 'strict-e2e-summary.json'),
      JSON.stringify(summaryEvidence, null, 2),
      'utf-8',
    )

    expect(pageErrors, `Uncaught page errors: ${pageErrors.join(' | ')}`).toEqual([])
    expect(consoleErrors, `Console errors: ${consoleErrors.join(' | ')}`).toEqual([])
    expect(
      failedNetworkRequests,
      `Failed network requests: ${failedNetworkRequests.join(' | ')}`,
    ).toEqual([])
  })
})
