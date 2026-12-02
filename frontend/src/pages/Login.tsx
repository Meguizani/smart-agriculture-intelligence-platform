import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { Eye, EyeOff, Leaf, LockKeyhole, Mail } from 'lucide-react'
import axios from 'axios'
import { useAuth } from '../context/AuthContext'

export default function Login() {
  const { login } = useAuth()
  const navigate = useNavigate()

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setError('')
    setLoading(true)

    try {
      await login({ email, password })
      navigate('/dashboard')
    } catch (err) {
      if (axios.isAxiosError(err)) {
        const detail = err.response?.data?.detail
        setError(
          typeof detail === 'string'
            ? detail
            : 'Impossible de se connecter. Vérifiez vos identifiants.',
        )
      } else {
        setError('Une erreur inattendue est survenue.')
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="min-h-screen bg-[#f6f8f3] flex items-center justify-center p-4">
      <div className="grid w-full max-w-6xl overflow-hidden rounded-3xl bg-white shadow-xl md:grid-cols-2">

        {/* Partie présentation */}
        <section className="relative hidden min-h-[650px] flex-col justify-between overflow-hidden bg-[#173f2b] p-12 text-white md:flex">
          <div className="absolute inset-0 opacity-20">
            <img
              src="/agriculture-field.jpg"
              alt=""
              className="h-full w-full object-cover"
            />
          </div>

          <div className="relative z-10">
            <div className="flex items-center gap-3">
              <div className="rounded-xl bg-white/15 p-3">
                <Leaf size={28} />
              </div>
              <div>
                <h1 className="text-2xl font-bold tracking-wide">SAIP</h1>
                <p className="text-xs text-green-100">
                  SMART AGRICULTURE
                </p>
              </div>
            </div>
          </div>

          <div className="relative z-10 max-w-md">
            <p className="mb-4 text-sm font-semibold uppercase tracking-[0.2em] text-green-300">
              Agriculture intelligente
            </p>
            <h2 className="text-4xl font-bold leading-tight">
              Cultiver aujourd'hui,
              <br />
              anticiper demain.
            </h2>
            <p className="mt-6 leading-7 text-green-100">
              Une plateforme intelligente pour surveiller vos exploitations,
              analyser vos parcelles et exploiter la puissance des données
              agricoles.
            </p>
          </div>

          <p className="relative z-10 text-xs text-green-200">
            © 2026 SAIP — Smart Agriculture Intelligence Platform
          </p>
        </section>

        {/* Formulaire de connexion */}
        <section className="flex min-h-[650px] items-center justify-center p-7 sm:p-12">
          <div className="w-full max-w-md">

            <div className="mb-10 md:hidden">
              <div className="flex items-center gap-3 text-[#246b45]">
                <Leaf size={32} />
                <span className="text-2xl font-bold">SAIP</span>
              </div>
            </div>

            <div className="mb-8">
              <p className="mb-3 text-sm font-semibold uppercase tracking-widest text-[#39845a]">
                Bienvenue
              </p>
              <h2 className="text-3xl font-bold text-gray-900">
                Connectez-vous
              </h2>
              <p className="mt-3 text-sm leading-6 text-gray-500">
                Accédez à votre espace de gestion agricole.
              </p>
            </div>

            <form onSubmit={handleSubmit} className="space-y-6">

              <div>
                <label htmlFor="email" className="mb-2 block text-sm font-medium text-gray-700">
                  Adresse email
                </label>
                <div className="relative">
                  <Mail className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-400" size={19} />
                  <input
                    id="email"
                    type="email"
                    required
                    autoComplete="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="exemple@email.com"
                    className="w-full rounded-xl border border-gray-200 bg-gray-50 py-3.5 pl-12 pr-4 text-sm outline-none transition focus:border-[#39845a] focus:ring-2 focus:ring-green-100"
                  />
                </div>
              </div>

              <div>
                <label htmlFor="password" className="mb-2 block text-sm font-medium text-gray-700">
                  Mot de passe
                </label>
                <div className="relative">
                  <LockKeyhole className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-400" size={19} />
                  <input
                    id="password"
                    type={showPassword ? 'text' : 'password'}
                    required
                    autoComplete="current-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="Votre mot de passe"
                    className="w-full rounded-xl border border-gray-200 bg-gray-50 py-3.5 pl-12 pr-12 text-sm outline-none transition focus:border-[#39845a] focus:ring-2 focus:ring-green-100"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword(!showPassword)}
                    aria-label={showPassword ? 'Masquer le mot de passe' : 'Afficher le mot de passe'}
                    className="absolute right-4 top-1/2 -translate-y-1/2 text-gray-400 hover:text-gray-700"
                  >
                    {showPassword ? <EyeOff size={19} /> : <Eye size={19} />}
                  </button>
                </div>
              </div>

              {error && (
                <div role="alert" className="rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                  {error}
                </div>
              )}

              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-xl bg-[#246b45] py-3.5 font-semibold text-white transition hover:bg-[#194e32] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {loading ? 'Connexion en cours...' : 'Se connecter'}
              </button>

            </form>

            <p className="mt-10 text-center text-xs text-gray-400">
              SAIP · Smart Agriculture Intelligence Platform
            </p>
          </div>
        </section>
      </div>
    </main>
  )
}
