import { useState } from 'react'
import Header from './components/Header'
import Footer from './components/Footer'
import LoginModal from './components/LoginModal'
import CustomerPage from './components/CustomerPage'
import AdminPage from './components/AdminPage'
import './App.css'

export default function App() {
  const [user, setUser] = useState(null)
  const [showLogin, setShowLogin] = useState(false)

  const isAdmin = user?.role === 'admin'

  function handleLogin({ email, password }) {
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