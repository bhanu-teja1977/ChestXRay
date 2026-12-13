import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FlaskConical,
  GitCompare,
  ShieldCheck,
} from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import {
  BootstrapForestChart,
  GroupedComparisonChart,
} from '../components/ResearchCharts'
import { PageSkeleton } from '../components/Skeleton'
import type { EvaluatedModelSummary, ResearchSummary } from '../types/api'

type SplitTab = 'official_valid' | 'dev'

export function ModelComparisonPage() {
  const [data, setData] = useState<ResearchSummary | null>(null)
  const [splitTab, setSplitTab] = useState<SplitTab>('official_valid')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    apiClient
      .getResearchSummary()
      .then((res) => {
        if (active) setData(res)
      })
      .catch((err) => {
        if (active) {
          setError(
            err instanceof ApiError
              ? err.message
              : 'Unable to load verified model comparison metrics.',
          )
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  if (loading) {
    return <PageSkeleton cards={4} />
  }

  if (error || !data) {
    return (
      <div
        role="alert"
        className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800"
      >
        {error || 'Model comparison artifacts are currently unavailable.'}
      </div>
    )
  }

  const dense: EvaluatedModelSummary | undefined = data.models.find(
    (m) => m.architecture === 'densenet121',
  )
  const swin: EvaluatedModelSummary | undefined = data.models.find(
    (m) => m.architecture === 'swin_t',
  )

  if (!dense || !swin) {
    return (
      <div className="rounded-xl border border-amber-200 bg-amber-50 p-6 text-sm text-amber-900">
        Both DenseNet-121 and Swin-Tiny evaluation artifacts are required for comparison.
      </div>
    )
  }

  const denseSplit =
    splitTab === 'official_valid' ? dense.official_valid_evaluation : dense.dev_evaluation
  const swinSplit =
    splitTab === 'official_valid' ? swin.official_valid_evaluation : swin.dev_evaluation

  const chartData = [
    {
      label: 'Macro AUROC',
      denseNetValue: denseSplit.overall.macro_roc_auc,
      swinValue: swinSplit.overall.macro_roc_auc,
    },
    {
      label: 'Macro F1-score',
      denseNetValue: denseSplit.overall.macro_f1,
      swinValue: swinSplit.overall.macro_f1,
    },
    {
      label: 'Macro Precision',
      denseNetValue: denseSplit.overall.macro_precision,
      swinValue: swinSplit.overall.macro_precision,
    },
    {
      label: 'Macro Sensitivity / Recall',
      denseNetValue: denseSplit.overall.macro_sensitivity,
      swinValue: swinSplit.overall.macro_sensitivity,
    },
    {
      label: 'Macro Specificity',
      denseNetValue: denseSplit.overall.macro_specificity,
      swinValue: swinSplit.overall.macro_specificity,
    },
  ]

  const swinByLabel = Object.fromEntries(swinSplit.per_class.map((r) => [r.disease_label, r]))

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-900">
            <GitCompare className="h-6 w-6 text-sky-700" />
            Model Comparison: DenseNet-121 vs Swin-Tiny
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Verified CPU FP32 evaluation across CheXpert-v1.0-small with paired 5,000-replicate
            patient-level bootstrap confidence intervals.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Link
            to="/research"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <FlaskConical className="h-4 w-4 text-sky-700" />
            Dataset & Plots
          </Link>
          <Link
            to="/models/status"
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800"
          >
            <Cpu className="h-4 w-4" />
            Live Model Status
          </Link>
        </div>
      </div>

      {/* Explicit Methodology & Non-Controlled Comparison Disclosure */}
      <div
        role="note"
        data-testid="comparison-disclosure-banner"
        className="rounded-xl border border-amber-300 bg-amber-50/80 p-4 text-xs text-amber-950"
      >
        <p className="flex items-center gap-2 font-bold">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-700" />
          Experimental Scope & Non-Controlled Training Disclosure
        </p>
        <ul className="mt-2 list-disc space-y-1 pl-5">
          {data.comparison_disclosures.map((note, idx) => (
            <li key={idx}>{note}</li>
          ))}
        </ul>
      </div>

      {/* Architecture & Efficiency Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {[
          { model: dense, badge: 'Primary Baseline', accent: 'border-sky-200 bg-sky-50/40' },
          { model: swin, badge: 'Comparison Architecture', accent: 'border-indigo-200 bg-indigo-50/40' },
        ].map(({ model, badge, accent }) => {
          const off = model.official_valid_evaluation
          return (
            <section
              key={model.architecture}
              data-testid={`comparison-card-${model.architecture}`}
              className={`rounded-xl border p-5 shadow-sm ${accent}`}
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h2 className="text-base font-bold text-slate-900">{model.display_name}</h2>
                  <p className="text-xs text-slate-600">
                    <code>{model.model_version}</code>
                  </p>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-slate-700 shadow-xs">
                    {badge}
                  </span>
                  {model.provenance_verified && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-semibold text-emerald-800">
                      <CheckCircle2 className="h-3 w-3" /> SHA-256 Verified
                    </span>
                  )}
                </div>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                <div className="rounded-lg bg-white p-2.5 shadow-xs">
                  <p className="text-[11px] text-slate-500">Parameters</p>
                  <p className="mt-0.5 font-mono text-sm font-bold text-slate-900">
                    {(model.total_parameters / 1_000_000).toFixed(2)}M
                  </p>
                </div>
                <div className="rounded-lg bg-white p-2.5 shadow-xs">
                  <p className="text-[11px] text-slate-500">Mean Latency</p>
                  <p className="mt-0.5 font-mono text-sm font-bold text-slate-900">
                    {off.mean_latency_ms ? `${off.mean_latency_ms.toFixed(2)} ms` : '—'}
                  </p>
                </div>
                <div className="rounded-lg bg-white p-2.5 shadow-xs">
                  <p className="text-[11px] text-slate-500">Best Epoch</p>
                  <p className="mt-0.5 font-mono text-sm font-bold text-slate-900">
                    Epoch {model.best_epoch}
                  </p>
                </div>
                <div className="rounded-lg bg-white p-2.5 shadow-xs">
                  <p className="text-[11px] text-slate-500">Official AUROC</p>
                  <p className="mt-0.5 font-mono text-sm font-bold text-slate-900">
                    {off.overall.macro_roc_auc?.toFixed(4) ?? 'N/A'}
                  </p>
                </div>
              </div>

              <p className="mt-3 text-xs text-slate-600">{model.training_config_summary}</p>
            </section>
          )
        })}
      </div>

      {/* Split Switcher: Official Validation vs Development */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-lg font-bold text-slate-900">
              {splitTab === 'official_valid'
                ? 'Official Validation Cohort (202 Frontal Images · 200 Patients)'
                : 'Patient-Disjoint Development Split (38,132 Frontal Images · 12,907 Patients)'}
            </h2>
            <p className="text-xs text-slate-500">
              {splitTab === 'official_valid'
                ? 'Held-out evaluation using checkpoint-stored dev-tuned thresholds. Never tuned on official validation.'
                : 'Internal validation split used for checkpoint selection and threshold tuning.'}
            </p>
          </div>

          <div
            role="tablist"
            aria-label="Evaluation Split"
            className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1 text-xs font-semibold"
          >
            <button
              type="button"
              role="tab"
              aria-selected={splitTab === 'official_valid'}
              data-testid="tab-official-valid"
              onClick={() => setSplitTab('official_valid')}
              className={`rounded-md px-3 py-1.5 transition ${
                splitTab === 'official_valid'
                  ? 'bg-white text-sky-800 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Official Validation (202)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={splitTab === 'dev'}
              data-testid="tab-dev-split"
              onClick={() => setSplitTab('dev')}
              className={`rounded-md px-3 py-1.5 transition ${
                splitTab === 'dev'
                  ? 'bg-white text-sky-800 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Development Split (38,132)
            </button>
          </div>
        </div>

        <GroupedComparisonChart data={chartData} testId="model-comparison-chart" />

        <div className="overflow-x-auto pt-2">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 uppercase text-slate-500">
              <tr>
                <th className="py-2 pr-3">Metric</th>
                <th className="py-2 pr-3">DenseNet-121</th>
                <th className="py-2 pr-3">Swin-Tiny</th>
                <th className="py-2">Delta (DenseNet − Swin)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {[
                ['Macro AUROC', denseSplit.overall.macro_roc_auc, swinSplit.overall.macro_roc_auc],
                ['Micro AUROC', denseSplit.overall.micro_roc_auc, swinSplit.overall.micro_roc_auc],
                ['Macro F1-score', denseSplit.overall.macro_f1, swinSplit.overall.macro_f1],
                ['Micro F1-score', denseSplit.overall.micro_f1, swinSplit.overall.micro_f1],
                ['Macro Precision', denseSplit.overall.macro_precision, swinSplit.overall.macro_precision],
                ['Macro Sensitivity', denseSplit.overall.macro_sensitivity, swinSplit.overall.macro_sensitivity],
                ['Macro Specificity', denseSplit.overall.macro_specificity, swinSplit.overall.macro_specificity],
                ['Hamming Loss (known)', denseSplit.overall.hamming_loss_known, swinSplit.overall.hamming_loss_known],
              ].map(([name, dVal, sVal]) => {
                const dNum = typeof dVal === 'number' ? dVal : null
                const sNum = typeof sVal === 'number' ? sVal : null
                const delta = dNum !== null && sNum !== null ? dNum - sNum : null
                return (
                  <tr key={String(name)}>
                    <td className="py-2 pr-3 font-medium text-slate-900">{name}</td>
                    <td className="py-2 pr-3 font-mono">{dNum !== null ? dNum.toFixed(4) : 'N/A'}</td>
                    <td className="py-2 pr-3 font-mono">{sNum !== null ? sNum.toFixed(4) : 'N/A'}</td>
                    <td className="py-2 font-mono font-semibold text-slate-700">
                      {delta !== null ? `${delta >= 0 ? '+' : ''}${delta.toFixed(4)}` : 'N/A'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Paired 5,000-Replicate Patient-Level Bootstrap CIs */}
      <section
        data-testid="bootstrap-section"
        className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4"
      >
        <div>
          <h2 className="text-lg font-bold text-slate-900">
            Paired Patient-Level Bootstrap ({data.bootstrap.bootstrap_replicates.toLocaleString()}{' '}
            Replicates)
          </h2>
          <p className="mt-1 text-xs text-slate-600">
            Resampled by {data.bootstrap.resampling_unit} ({data.bootstrap.unique_patients} unique
            patients, {data.bootstrap.images} frontal images, seed {data.bootstrap.seed}). Positive
            values indicate higher score for DenseNet-121 over Swin-Tiny on this official cohort.
          </p>
        </div>

        <BootstrapForestChart
          rows={data.bootstrap.aggregate_results}
          testId="bootstrap-forest-chart"
        />
      </section>

      {/* Per-Disease Comparison Table */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div>
          <h2 className="text-lg font-bold text-slate-900">
            Per-Disease Performance ({splitTab === 'official_valid' ? 'Official Valid' : 'Dev Split'})
          </h2>
          <p className="text-xs text-slate-500">
            Labels with zero positive samples (e.g., Fracture on official validation) report AUROC
            as N/A rather than fabricated values.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs" data-testid="per-disease-comparison-table">
            <thead className="border-b border-slate-200 uppercase text-slate-500">
              <tr>
                <th className="py-2 pr-3">Pathology Label</th>
                <th className="py-2 pr-3">Pos / Neg</th>
                <th className="py-2 pr-3">DenseNet AUROC</th>
                <th className="py-2 pr-3">Swin AUROC</th>
                <th className="py-2 pr-3">DenseNet F1</th>
                <th className="py-2 pr-3">Swin F1</th>
                <th className="py-2">Thresholds (D / S)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {denseSplit.per_class.map((row) => {
                const sRow = swinByLabel[row.disease_label]
                const lowSupport = row.support_positive < 10
                return (
                  <tr key={row.disease_label} className={lowSupport ? 'bg-amber-50/40' : ''}>
                    <td className="py-2 pr-3 font-medium text-slate-900">
                      {row.disease_label}
                      {row.support_positive <= 1 && (
                        <span className="ml-1.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                          Low support
                        </span>
                      )}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-600">
                      {row.support_positive} / {row.support_negative}
                    </td>
                    <td className="py-2 pr-3 font-mono font-semibold text-sky-900">
                      {row.auroc !== null ? row.auroc.toFixed(4) : 'N/A'}
                    </td>
                    <td className="py-2 pr-3 font-mono font-semibold text-indigo-800">
                      {sRow && sRow.auroc !== null ? sRow.auroc.toFixed(4) : 'N/A'}
                    </td>
                    <td className="py-2 pr-3 font-mono">{row.f1_score.toFixed(4)}</td>
                    <td className="py-2 pr-3 font-mono">
                      {sRow ? sRow.f1_score.toFixed(4) : 'N/A'}
                    </td>
                    <td className="py-2 font-mono text-slate-500">
                      {row.threshold.toFixed(2)} / {sRow ? sRow.threshold.toFixed(2) : '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div className="flex items-start gap-2 rounded-lg bg-slate-50 p-3 text-xs text-slate-600">
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
          <span>{data.clinical_disclaimer}</span>
        </div>
      </section>
    </div>
  )
}
