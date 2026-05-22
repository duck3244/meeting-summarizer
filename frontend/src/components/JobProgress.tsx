import type { JobState } from '../types'

const STEP_LABELS: Record<string, string> = {
  queued: '대기 중',
  starting: '시작 중',
  preprocess: '오디오 전처리',
  transcribe: '음성 인식 (ASR)',
  diarize: '화자 분리',
  align: '화자-텍스트 정렬',
  summarize: 'LLM 요약 생성',
  export: '결과 내보내기',
  done: '완료',
  failed: '실패',
}

export default function JobProgress({ job }: { job: JobState }) {
  const pct = Math.round(job.progress * 100)
  const label = STEP_LABELS[job.step] ?? job.step

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-2 flex items-center justify-between text-sm">
        <span className="font-medium text-slate-700">{label}</span>
        <span className="text-slate-500">{pct}%</span>
      </div>
      <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
        <div
          className="h-full rounded-full bg-indigo-600 transition-all duration-500"
          style={{ width: `${pct}%` }}
        />
      </div>
      <p className="mt-3 text-xs text-slate-500">
        파일: {job.filename} · 작업 ID: {job.id}
      </p>
    </div>
  )
}
