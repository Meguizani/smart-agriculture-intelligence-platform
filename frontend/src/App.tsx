import { Navigate, Route, Routes } from 'react-router-dom'

import AnalysisHistory from './pages/AnalysisHistory'
import CropCycles from './pages/CropCycles'
import DroneGallery from './pages/DroneGallery'
import Analytics from './pages/Analytics'
import Fields from './pages/Fields'
import Login from './pages/Login'
import Dashboard from './pages/Dashboard'
import Farms from './pages/Farms'
import ProtectedRoute from './components/common/ProtectedRoute'
import MainLayout from './layouts/MainLayout'





function Settings() {
  return <h2 className="text-2xl font-bold">Settings</h2>
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />

      <Route element={<ProtectedRoute />}>
        <Route element={<MainLayout />}>
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/farms" element={<Farms />} />
          <Route path="/fields" element={<Fields />} />
          <Route path="/crop-cycles" element={<CropCycles />} />
          <Route path="/gallery" element={<DroneGallery />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="/analysis-history" element={<AnalysisHistory />} />
        </Route>
      </Route>

      <Route path="/" element={<Navigate to="/dashboard" replace />} />
      <Route path="*" element={<Navigate to="/dashboard" replace />} />
    </Routes>
  )
}
