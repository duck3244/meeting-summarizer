import {
  Bar,
  BarChart,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { SpeakerStat } from '../types'

const COLORS = [
  '#6366f1', '#06b6d4', '#f59e0b', '#ec4899',
  '#10b981', '#8b5cf6', '#ef4444', '#14b8a6',
]

export default function SpeakerStats({ stats }: { stats: SpeakerStat[] }) {
  if (stats.length === 0) {
    return <p className="text-sm text-slate-500">통계 데이터가 없습니다.</p>
  }

  return (
    <div className="grid gap-8 md:grid-cols-2">
      <div>
        <h3 className="mb-2 text-sm font-semibold text-slate-700">
          발화 시간 분포 (초)
        </h3>
        <ResponsiveContainer width="100%" height={260}>
          <PieChart>
            <Pie
              data={stats}
              dataKey="duration"
              nameKey="speaker"
              cx="50%"
              cy="50%"
              outerRadius={90}
            >
              {stats.map((_, i) => (
                <Cell key={i} fill={COLORS[i % COLORS.length]} />
              ))}
            </Pie>
            <Tooltip />
            <Legend />
          </PieChart>
        </ResponsiveContainer>
      </div>

      <div>
        <h3 className="mb-2 text-sm font-semibold text-slate-700">
          발화 횟수 (턴)
        </h3>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={stats}>
            <XAxis dataKey="speaker" fontSize={12} />
            <YAxis allowDecimals={false} fontSize={12} />
            <Tooltip />
            <Bar dataKey="turns" radius={[4, 4, 0, 0]}>
              {stats.map((_, i) => (
                <Cell key={i} fill={COLORS[i % COLORS.length]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
