import { applyTheme } from './theme'

export function initTheme(): void {
  try {
    const saved = localStorage.getItem('litearm-station-theme')
    if (saved === 'light' || saved === 'dark') {
      applyTheme(saved)
      return
    }
  } catch {
    // ignore
  }
  if (window.matchMedia?.('(prefers-color-scheme: dark)').matches) applyTheme('dark')
}
