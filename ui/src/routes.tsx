import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { AppShell } from './layout/AppShell'

const ControlPage = lazy(() => import('./features/control/ControlPage').then((m) => ({ default: m.ControlPage })))
const DevicesPage = lazy(() => import('./features/devices/DevicesPage').then((m) => ({ default: m.DevicesPage })))
const SettingsPage = lazy(() => import('./features/settings/SettingsPage').then((m) => ({ default: m.SettingsPage })))
const LogsPage = lazy(() => import('./features/logs/LogsPage').then((m) => ({ default: m.LogsPage })))

export function AppRoutes() {
  return (
    <Suspense fallback={<div className="flex h-screen items-center justify-center text-sm text-muted-foreground">LiteArm Station</div>}>
      <Routes>
        <Route element={<AppShell />}>
          <Route index element={<Navigate to="/control" replace />} />
          <Route path="/control" element={<ControlPage />} />
          <Route path="/devices" element={<DevicesPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/logs" element={<LogsPage />} />
          <Route path="*" element={<Navigate to="/control" replace />} />
        </Route>
      </Routes>
    </Suspense>
  )
}
