import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { Toaster } from 'sonner'
import './styles/index.css'
import './i18n'
import { AppRoutes } from './routes'
import { ErrorBoundary } from './components/ErrorBoundary'
import { stationClient } from './lib/stationClient'
import { initTheme } from './lib/initTheme'

initTheme()
stationClient.connect()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ErrorBoundary>
      <BrowserRouter>
        <Toaster position="bottom-right" richColors />
        <AppRoutes />
      </BrowserRouter>
    </ErrorBoundary>
  </StrictMode>,
)
