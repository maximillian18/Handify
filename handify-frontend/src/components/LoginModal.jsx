import { useEffect, useState } from 'react'
import { Sparkle } from './icons'

/**
 * Login modal (matches the "Login" Figma screen).
 * Calls onSubmit({ email, password }) — App.jsx decides the role.
 */
export default function LoginModal({ onClose, onSubmit }) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')

  // Close on Escape key
  useEffect(() => {
    const onKey = (e) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  function submit(e) {
    e.preventDefault()
    onSubmit({ email, password })
  }

  return (
    <div className="modal-overlay" onMouseDown={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-label="Masuk ke Handify"
        onMouseDown={(e) => e.stopPropagation()}>

        <div className="modal__brand">
          <span className="n">Handify <Sparkle className="brand__star" /></span>
          <p className="modal__tag">Inclusive Shopping Expirience</p>
        </div>

        <form onSubmit={submit}>
          <div className="form-group">
            <label htmlFor="email">Email</label>
            <input
              id="email"
              className="input"
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="nama@email.com"
              autoComplete="email"
              required
            />
          </div>

          <div className="form-group">
            <label htmlFor="password">Password</label>
            <input
              id="password"
              className="input"
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              autoComplete="current-password"
              required
            />
          </div>

          <button className="btn btn--grad btn--block btn--lg" type="submit">Masuk</button>
        </form>

        <p className="modal__hint">
          Demo peran: email diawali <b>admin</b> &rarr; halaman Admin &middot; email lain &rarr; halaman Pelanggan.
        </p>
      </div>
    </div>
  )
}
