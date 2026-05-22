import { useState } from 'react'
import { downloadUrl } from '../api'
import type { JobResult } from '../types'
import SpeakerStats from './SpeakerStats'

type Tab = 'transcript' | 'summary' | 'stats'

const SPEAKER_COLORS = [
  '#6366f1', '#06b6d4', '#f59e0b', '#ec4899',
  '#10b981', '#8b5cf6', '#ef4444', '#14b8a6',
]

function formatTimestamp(seconds: number): string {
  const h = Math.floor(seconds / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  const s = Math.floor(seconds % 60)
  return [h, m, s].map((n) => String(n).padStart(2, '0')).join(':')
}

export default function ResultTabs({ result }: { result: JobResult }) {
  const [tab, setTab] = useState<Tab>('transcript')

  const speakers = [...new Set(result.transcript.map((s) => s.speaker))]
  const colorOf = (speaker: string) =>
    SPEAKER_COLORS[speakers.indexOf(speaker) % SPEAKER_COLORS.length]

  const tabs: { key: Tab; label: string }[] = [
    { key: 'transcript', label: '녹취록' },
    { key: 'summary', label: '요약' },
    { key: 'stats', label: '통계' },
  ]

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
      <div className="flex border-b border-slate-200">
        {tabs.map((t) => (
          <button
            key={t.key}
            onClick={() => setTab(t.key)}
            className={
              'px-5 py-3 text-sm font-medium transition ' +
              (tab === t.key
                ? 'border-b-2 border-indigo-600 text-indigo-700'
                : 'text-slate-500 hover:text-slate-700')
            }
          >
            {t.label}
          </button>
        ))}
      </div>

      <div className="p-6">
        {tab === 'transcript' && (
          <div className="flex flex-col gap-2">
            {result.transcript.map((seg, i) => (
              <p key={i} className="text-sm leading-relaxed">
                <span className="mr-2 font-mono text-xs text-slate-400">
                  [{formatTimestamp(seg.start)}]
                </span>
                <span
                  className="font-semibold"
                  style={{ color: colorOf(seg.speaker) }}
                >
                  {seg.speaker}:
                </span>{' '}
                <span className="text-slate-700">{seg.text}</span>
              </p>
            ))}
          </div>
        )}

        {tab === 'summary' && (
          <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-700">
            {result.summary || '요약이 생성되지 않았습니다.'}
          </div>
        )}

        {tab === 'stats' && <SpeakerStats stats={result.stats} />}
      </div>

      <div className="flex flex-wrap gap-2 border-t border-slate-200 p-4">
        <span className="self-center text-sm font-medium text-slate-600">
          다운로드:
        </span>
        {result.formats.map((fmt) => (
          <a
            key={fmt}
            href={downloadUrl(result.id, fmt)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:border-indigo-400 hover:text-indigo-700"
          >
            {fmt.toUpperCase()}
          </a>
        ))}
      </div>
    </div>
  )
}
