import { Sparkle, ArrowRight } from './icons'

/**
 * Top navigation bar.
 * - Shows "Log In" when logged out, "Log Out" when logged in.
 * - "Go Translate" button is hidden on the admin page (showTranslate=false).
 */
export default function Header({ user, onLoginClick, onLogout, showTranslate, onTranslateClick }) {
  return (
    <header className="header" id="top">
      <div className="header__inner">
        <a className="brand" href="#top" aria-label="Handify beranda">
          <span className="brand__name">Handify</span>
          <Sparkle className="brand__star" />
        </a>

        <nav className="header__nav">
          {user ? (
            <button className="link-btn" onClick={onLogout}>Log Out</button>
          ) : (
            <button className="link-btn" onClick={onLoginClick}>Log In</button>
          )}

          {showTranslate && (
            <button className="btn btn--grad btn--pill" onClick={onTranslateClick}>
              Go Translate <ArrowRight className="icon" />
            </button>
          )}
        </nav>
      </div>
    </header>
  )
}
