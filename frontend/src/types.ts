export type JobStatus = 'queued' | 'processing' | 'completed' | 'failed'

export interface JobState {
  id: string
  filename: string
  status: JobStatus
  progress: number
  step: string
  error: string | null
  created_at: number
}

export interface Segment {
  start: number
  end: number
  speaker: string
  text: string
}

export interface SpeakerStat {
  speaker: string
  duration: number
  turns: number
}

export interface JobResult {
  id: string
  transcript: Segment[]
  summary: string
  stats: SpeakerStat[]
  formats: string[]
}
