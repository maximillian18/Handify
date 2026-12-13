import { useState } from 'react'
import Header from './components/Header'
import Footer from './components/Footer'
import LoginModal from './components/LoginModal'
import CustomerPage from './components/CustomerPage'
import AdminPage from './components/AdminPage'
import './App.css'

/**
 * Root component.
 *
 * Routing is role-based (no router library needed for 2 views):
 *   - logged out, or logged in as "customer"  ->  CustomerPage (landing + translator)
 *   - logged in as "admin"                     ->  AdminPage
 *
 * The AI model + real authentication are built by the backend. See handleLogin().
 */
export default function App() {
  const [user, setUser] = useState(null)       // { email, role } | null
  const [showLogin, setShowLogin] = useState(false)

  const isAdmin = user?.role === 'admin'

  function handleLogin({ email, password }) {
    // ====== TITIK INTEGRASI BACKEND / AUTENTIKASI ======
    // Ganti blok ini dengan autentikasi asli, contohnya:
    //
    //   const res = await fetch('/api/login', {
    //     method: 'POST',
    //     headers: { 'Content-Type': 'application/json' },
    //     body: JSON.stringify({ email, password }),
    //   })
    //   const data = await res.json()        // { role: 'admin' | 'customer' }
    //   setUser({ email, role: data.role })
    //
    // Sementara (demo), peran ditentukan dari email:
    const role = email.trim().toLowerCase().startsWith('admin') ? 'admin' : 'customer'
    setUser({ email, role })
    setShowLogin(false)
  }

  function handleLogout() {
    setUser(null)
    setShowLogin(false)
  }

  function goTranslate() {
    document.getElementById('translate')?.scrollIntoView({ behavior: 'smooth' })
  }

  return (
    <div className="app">
      <Header
        user={user}
        onLoginClick={() => setShowLogin(true)}
        onLogout={handleLogout}
        showTranslate={!isAdmin}
        onTranslateClick={goTranslate}
      />

      <main className="page">
        {isAdmin ? <AdminPage /> : <CustomerPage />}
      </main>

      <Footer />

      {showLogin && (
        <LoginModal onClose={() => setShowLogin(false)} onSubmit={handleLogin} />
      )}
    </div>
  )
}
