import { useState } from 'react'
import type { CreateJobOptions } from '../api'

interface Props {
  disabled: boolean
  onSubmit: (opts: CreateJobOptions) => void
}

export default function UploadForm({ disabled, onSubmit }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [language, setLanguage] = useState('ko')
  const [enableDiarization, setEnableDiarization] = useState(false)
  const [enableSummary, setEnableSummary] = useState(true)

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (file) onSubmit({ file, language, enableDiarization, enableSummary })
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="flex flex-col gap-5 rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
    >
      <div>
        <label className="mb-1 block text-sm font-medium text-slate-700">
          오디오 / 영상 파일
        </label>
        <input
          type="file"
          accept=".mp3,.wav,.flac,.ogg,.mp4,.webm,.m4a,.avi"
          disabled={disabled}
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="block w-full text-sm text-slate-600 file:mr-4 file:rounded-lg file:border-0 file:bg-indigo-50 file:px-4 file:py-2 file:text-sm file:font-medium file:text-indigo-700 hover:file:bg-indigo-100"
        />
      </div>

      <div>
        <span className="mb-1 block text-sm font-medium text-slate-700">
          언어
        </span>
        <div className="flex gap-4 text-sm">
          {['ko', 'en'].map((lang) => (
            <label key={lang} className="flex items-center gap-1.5">
              <input
                type="radio"
                name="language"
                value={lang}
                checked={language === lang}
                disabled={disabled}
                onChange={() => setLanguage(lang)}
              />
              {lang === 'ko' ? '한국어' : 'English'}
            </label>
          ))}
        </div>
      </div>

      <label className="flex items-center gap-2 text-sm text-slate-700">
        <input
          type="checkbox"
          checked={enableDiarization}
          disabled={disabled}
          onChange={(e) => setEnableDiarization(e.target.checked)}
        />
        화자 분리 (speaker diarization)
      </label>

      <label className="flex items-center gap-2 text-sm text-slate-700">
        <input
          type="checkbox"
          checked={enableSummary}
          disabled={disabled}
          onChange={(e) => setEnableSummary(e.target.checked)}
        />
        LLM 요약 생성
      </label>

      <button
        type="submit"
        disabled={disabled || !file}
        className="rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
      >
        분석 시작
      </button>
    </form>
  )
}
