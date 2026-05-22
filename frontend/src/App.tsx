import { useEffect, useState } from 'react'
import { createJob, getJob, getResult, type CreateJobOptions } from './api'
import type { JobResult, JobState } from './types'
import UploadForm from './components/UploadForm'
import JobProgress from './components/JobProgress'
import ResultTabs from './components/ResultTabs'

export default function App() {
  const [job, setJob] = useState<JobState | null>(null)
  const [result, setResult] = useState<JobResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  const running =
    job !== null && (job.status === 'queued' || job.status === 'processing')

  // Poll the job status while it is queued or processing.
  useEffect(() => {
    if (!job || !running) return
    const timer = setInterval(async () => {
      try {
        const next = await getJob(job.id)
        setJob(next)
        if (next.status === 'completed') {
          setResult(await getResult(next.id))
        } else if (next.status === 'failed') {
          setError(next.error ?? '처리 중 오류가 발생했습니다.')
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e))
      }
    }, 1500)
    return () => clearInterval(timer)
  }, [job, running])

  async function handleSubmit(opts: CreateJobOptions) {
    setError(null)
    setResult(null)
    setJob(null)
    try {
      setJob(await createJob(opts))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  function handleReset() {
    setJob(null)
    setResult(null)
    setError(null)
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-3xl px-6 py-5">
          <h1 className="text-xl font-bold">🎙️ Meeting Summarizer</h1>
          <p className="text-sm text-slate-500">
            회의 음성을 자동으로 전사 · 화자 분리 · 요약합니다.
          </p>
        </div>
      </header>

      <main className="mx-auto flex max-w-3xl flex-col gap-6 px-6 py-8">
        <UploadForm disabled={running} onSubmit={handleSubmit} />

        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            오류: {error}
          </div>
        )}

        {job && <JobProgress job={job} />}

        {result && <ResultTabs result={result} />}

        {(result || (job && job.status === 'failed')) && (
          <button
            onClick={handleReset}
            className="self-start text-sm font-medium text-indigo-600 hover:text-indigo-800"
          >
            새 분석 시작
          </button>
        )}
      </main>
    </div>
  )
}
