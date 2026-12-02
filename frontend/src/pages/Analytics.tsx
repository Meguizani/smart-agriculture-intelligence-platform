
import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  Camera,
  RefreshCw,
  Sprout,
  Map,
  HardDrive,
  AlertCircle,
} from 'lucide-react'

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Legend,
  LineChart,
  Line,
} from 'recharts'

import {
  getAnalyticsOverview,
  type AnalyticsOverview,
} from '../services/analyticsService'

import {
  getFarms,
  type Farm,
} from '../services/farmService'

import {
  getFields,
  type Field,
} from '../services/fieldService'

const CHART_COLORS = [
  '#2563eb',
  '#16a34a',
  '#f59e0b',
  '#8b5cf6',
  '#ec4899',
]

const formatStorage = (bytes: number) => {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }

  if (bytes < 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
  }

  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`
}

interface StatCardProps {
  title: string
  value: string | number
  subtitle: string
  icon: React.ReactNode
  iconColor: string
}

function StatCard({
  title,
  value,
  subtitle,
  icon,
  iconColor,
}: StatCardProps) {
  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
      <div className="flex items-center justify-between">
        <p className="text-sm font-medium text-gray-500">{title}</p>
        <div className={`rounded-lg bg-gray-50 p-2 ${iconColor}`}>
          {icon}
        </div>
      </div>

      <p className="mt-4 text-3xl font-bold text-gray-900">{value}</p>
      <p className="mt-1 text-xs text-gray-400">{subtitle}</p>
    </div>
  )
}

interface ChartCardProps {
  title: string
  subtitle: string
  children: React.ReactNode
}

function ChartCard({ title, subtitle, children }: ChartCardProps) {
  return (
    <section className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
      <div className="mb-5">
        <h2 className="font-semibold text-gray-900">{title}</h2>
        <p className="mt-1 text-xs text-gray-500">{subtitle}</p>
      </div>

      <div className="h-72 w-full">
        {children}
      </div>
    </section>
  )
}

export default function Analytics() {
  const [data, setData] = useState<AnalyticsOverview | null>(null)

  const [farms, setFarms] = useState<Farm[]>([])
  const [fields, setFields] = useState<Field[]>([])

  const [selectedFarmId, setSelectedFarmId] = useState('')
  const [selectedFieldId, setSelectedFieldId] = useState('')

  const [farmError, setFarmError] = useState('')
  const [fieldError, setFieldError] = useState('')

  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')

  // Load analytics according to selected filters
  const loadAnalytics = useCallback(async (refresh = false) => {
    if (refresh) {
      setRefreshing(true)
    } else {
      setLoading(true)
    }

    setError('')

    try {
      const result = await getAnalyticsOverview(
        selectedFarmId || undefined,
        selectedFieldId || undefined
      )

      setData(result)
    } catch {
      setError(
        'Unable to load analytics data. Please check your connection.'
      )
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [selectedFarmId, selectedFieldId])

  // Load accessible farms
  useEffect(() => {
    const loadFarms = async () => {
      try {
        const result = await getFarms()
        setFarms(result)
      } catch {
        setFarmError('Unable to load farms.')
      }
    }

    void loadFarms()
  }, [])

  // Load fields whenever the selected farm changes
  useEffect(() => {
    setSelectedFieldId('')
    setFields([])
    setFieldError('')

    if (!selectedFarmId) {
      return
    }

    const loadFields = async () => {
      try {
        const result = await getFields(selectedFarmId)
        setFields(result)
      } catch {
        setFieldError('Unable to load fields.')
      }
    }

    void loadFields()
  }, [selectedFarmId])

  // Reload analytics whenever a filter changes
  useEffect(() => {
    void loadAnalytics()
  }, [loadAnalytics])

  if (loading) {
    return (
      <div className="flex min-h-96 items-center justify-center">
        <div className="text-center">
          <RefreshCw
            className="mx-auto animate-spin text-blue-600"
            size={30}
          />
          <p className="mt-3 text-sm text-gray-500">
            Loading agricultural analytics...
          </p>
        </div>
      </div>
    )
  }

  if (error && !data) {
    return (
      <div className="rounded-xl border border-red-200 bg-red-50 p-6 text-red-700">
        <div className="flex items-center gap-2">
          <AlertCircle size={20} />
          <p className="font-medium">{error}</p>
        </div>

        <button
          onClick={() => void loadAnalytics()}
          className="mt-4 rounded-lg bg-red-600 px-4 py-2 text-sm text-white hover:bg-red-700"
        >
          Try Again
        </button>
      </div>
    )
  }

  if (!data) return null

  const cropData = data.crop_distribution.map((item) => ({
    name: item.crop_type ?? 'Unknown',
    count: item.count,
  }))

  const statusData = data.cycle_status_distribution.map((item) => ({
    name: item.status ?? 'Unknown',
    value: item.count,
  }))

  const sensorData = data.sensor_distribution.map((item) => ({
    name: item.sensor_type?.toUpperCase() ?? 'UNKNOWN',
    value: item.count,
  }))

  const timelineData = data.image_timeline.map((item) => ({
    month: item.month,
    images: item.count,
  }))

  return (
    <div className="space-y-6">
      {/* Page header and filters */}
      <div className="flex flex-col justify-between gap-4 xl:flex-row xl:items-end">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">
            AI Analytics
          </h1>
          <p className="mt-1 text-sm text-gray-500">
            Agricultural insights and drone imagery statistics.
          </p>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          {/* Farm Filter */}
          <div className="flex flex-col gap-1">
            <label
              htmlFor="farm-filter"
              className="text-xs font-medium text-gray-500"
            >
              Filter by Farm
            </label>

            <select
              id="farm-filter"
              value={selectedFarmId}
              onChange={(event) => setSelectedFarmId(event.target.value)}
              className="min-w-48 rounded-lg border border-gray-200 bg-white px-3 py-2 text-sm text-gray-700 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
            >
              <option value="">All Farms</option>

              {farms.map((farm) => (
                <option key={farm.id} value={farm.id}>
                  {farm.name}
                </option>
              ))}
            </select>

            {farmError && (
              <p className="text-xs text-red-600">{farmError}</p>
            )}
          </div>

          {/* Field Filter */}
          <div className="flex flex-col gap-1">
            <label
              htmlFor="field-filter"
              className="text-xs font-medium text-gray-500"
            >
              Filter by Field
            </label>

            <select
              id="field-filter"
              value={selectedFieldId}
              onChange={(event) => setSelectedFieldId(event.target.value)}
              disabled={!selectedFarmId || fields.length === 0}
              className="min-w-48 rounded-lg border border-gray-200 bg-white px-3 py-2 text-sm text-gray-700 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100 disabled:cursor-not-allowed disabled:bg-gray-100 disabled:text-gray-400"
            >
              <option value="">All Fields</option>

              {fields.map((field) => (
                <option key={field.id} value={field.id}>
                  {field.name}
                </option>
              ))}
            </select>

            {fieldError && (
              <p className="text-xs text-red-600">{fieldError}</p>
            )}
          </div>

          {/* Refresh Button */}
          <button
            onClick={() => void loadAnalytics(true)}
            disabled={refreshing}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-gray-200 bg-white px-4 py-2 text-sm font-medium text-gray-700 shadow-sm hover:bg-gray-50 disabled:opacity-50"
          >
            <RefreshCw
              size={16}
              className={refreshing ? 'animate-spin' : ''}
            />
            Refresh Analytics
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800">
          {error} Showing the last successfully loaded data.
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Total Farms"
          value={data.total_farms}
          subtitle="Accessible farms"
          icon={<Map size={21} />}
          iconColor="text-blue-600"
        />

        <StatCard
          title="Total Fields"
          value={data.total_fields}
          subtitle={`${data.total_area_hectares.toFixed(2)} hectares`}
          icon={<Sprout size={21} />}
          iconColor="text-green-600"
        />

        <StatCard
          title="Crop Cycles"
          value={data.total_crop_cycles}
          subtitle={`${data.active_crop_cycles} active cycles`}
          icon={<Activity size={21} />}
          iconColor="text-purple-600"
        />

        <StatCard
          title="Drone Images"
          value={data.total_drone_images}
          subtitle={`${formatStorage(data.image_storage_bytes)} stored`}
          icon={<Camera size={21} />}
          iconColor="text-orange-600"
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <ChartCard
          title="Crop Distribution"
          subtitle="Number of crop cycles by crop type"
        >
          {cropData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={cropData}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="name" />
                <YAxis allowDecimals={false} />
                <Tooltip />
                <Bar
                  dataKey="count"
                  name="Crop Cycles"
                  fill="#2563eb"
                  radius={[6, 6, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <EmptyChart message="No crop data available" />
          )}
        </ChartCard>

        <ChartCard
          title="Crop Cycle Status"
          subtitle="Distribution of agricultural cycle statuses"
        >
          {statusData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={statusData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={95}
                  label={({ percent }) =>
                    `${((percent ?? 0) * 100).toFixed(0)}%`
                  }
                >
                  {statusData.map((_, index) => (
                    <Cell
                      key={`status-${index}`}
                      fill={CHART_COLORS[index % CHART_COLORS.length]}
                    />
                  ))}
                </Pie>
                <Tooltip />
                <Legend
                  verticalAlign="bottom"
                  height={36}
                  iconType="circle"
                />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <EmptyChart message="No crop cycle data available" />
          )}
        </ChartCard>

        <ChartCard
          title="Sensor Distribution"
          subtitle="Drone images grouped by sensor type"
        >
          {sensorData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={sensorData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={95}
                  label={({ percent }) =>
                    `${((percent ?? 0) * 100).toFixed(0)}%`
                  }
                >
                  {sensorData.map((_, index) => (
                    <Cell
                      key={`sensor-${index}`}
                      fill={CHART_COLORS[index % CHART_COLORS.length]}
                    />
                  ))}
                </Pie>
                <Tooltip />
                <Legend
                  verticalAlign="bottom"
                  height={36}
                  iconType="circle"
                />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <EmptyChart message="No sensor data available" />
          )}
        </ChartCard>

        <ChartCard
          title="Drone Image Timeline"
          subtitle="Monthly image acquisition activity"
        >
          {timelineData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={timelineData}
                margin={{ top: 10, right: 20, left: 0, bottom: 10 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  vertical={false}
                  stroke="#e5e7eb"
                />
                <XAxis
                  dataKey="month"
                  tick={{ fontSize: 12, fill: '#6b7280' }}
                  tickMargin={10}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fontSize: 12, fill: '#6b7280' }}
                  axisLine={false}
                  tickLine={false}
                  width={35}
                />
                <Tooltip
                  formatter={(value) => [`${value} images`, 'Drone Images']}
                  labelFormatter={(label) => `Month: ${label}`}
                  contentStyle={{
                    borderRadius: '10px',
                    border: '1px solid #e5e7eb',
                    boxShadow: '0 4px 12px rgba(0,0,0,0.08)',
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="images"
                  name="Drone Images"
                  stroke="#16a34a"
                  strokeWidth={3}
                  dot={{
                    r: 5,
                    fill: '#16a34a',
                    strokeWidth: 2,
                    stroke: '#ffffff',
                  }}
                  activeDot={{ r: 8 }}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <EmptyChart message="No image acquisition data available" />
          )}
        </ChartCard>
      </div>

      {/* Storage Overview */}
      <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="rounded-lg bg-purple-50 p-2 text-purple-600">
            <HardDrive size={22} />
          </div>

          <div>
            <h2 className="font-semibold text-gray-900">
              Image Storage Overview
            </h2>
            <p className="text-xs text-gray-500">
              Total original image storage across accessible farms.
            </p>
          </div>
        </div>

        <p className="mt-4 text-3xl font-bold text-gray-900">
          {formatStorage(data.image_storage_bytes)}
        </p>
      </div>
    </div>
  )
}

function EmptyChart({ message }: { message: string }) {
  return (
    <div className="flex h-full items-center justify-center text-sm text-gray-400">
      {message}
    </div>
  )
}

