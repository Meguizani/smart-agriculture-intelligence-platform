import api from './api'

export interface User {
  id: string
  email: string
  full_name: string
  role: 'admin' | 'farmer' | 'agronomist'
  is_active: boolean
  created_at: string
}

export interface RegisterData {
  email: string
  full_name: string
  password: string
}

export interface LoginData {
  email: string
  password: string
}

interface TokenResponse {
  access_token: string
  token_type: string
}

// Inscription
export const register = async (data: RegisterData): Promise<User> => {
  const response = await api.post<User>(
    '/api/v1/auth/register',
    data,
  )

  return response.data
}

// Connexion
export const login = async (data: LoginData): Promise<TokenResponse> => {
  const formData = new URLSearchParams()

  formData.append('username', data.email)
  formData.append('password', data.password)

  const response = await api.post<TokenResponse>(
    '/api/v1/auth/login',
    formData,
    {
      headers: {
        'Content-Type': 'application/x-www-form-urlencoded',
      },
    },
  )

  sessionStorage.setItem('access_token', response.data.access_token)

  return response.data
}

// Récupération du profil connecté
export const getCurrentUser = async (): Promise<User> => {
  const response = await api.get<User>('/api/v1/auth/me')

  return response.data
}

// Déconnexion
export const logout = (): void => {
  sessionStorage.removeItem('access_token')
}
