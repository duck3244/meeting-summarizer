import type { JobResult, JobState } from './types'

// Requests go through Vite's dev proxy (/api -> http://localhost:8000).
const BASE = '/api'

export interface CreateJobOptions {
  file: File
  language: string
  enableDiarization: boolean
  enableSummary: boolean
}

async function asError(res: Response): Promise<never> {
  let detail = `${res.status} ${res.statusText}`
  try {
    const body = await res.json()
    if (body?.detail) detail = body.detail
  } catch {
    /* response had no JSON body */
  }
  throw new Error(detail)
}

export async function createJob(opts: CreateJobOptions): Promise<JobState> {
  const form = new FormData()
  form.append('file', opts.file)
  form.append('language', opts.language)
  form.append('enable_diarization', String(opts.enableDiarization))
  form.append('enable_summary', String(opts.enableSummary))

  const res = await fetch(`${BASE}/jobs`, { method: 'POST', body: form })
  if (!res.ok) return asError(res)
  const { id } = (await res.json()) as { id: string }
  return getJob(id)
}

export async function getJob(id: string): Promise<JobState> {
  const res = await fetch(`${BASE}/jobs/${id}`)
  if (!res.ok) return asError(res)
  return (await res.json()) as JobState
}

export async function getResult(id: string): Promise<JobResult> {
  const res = await fetch(`${BASE}/jobs/${id}/result`)
  if (!res.ok) return asError(res)
  return (await res.json()) as JobResult
}

export function downloadUrl(id: string, fmt: string): string {
  return `${BASE}/jobs/${id}/download/${fmt}`
}
