import { Sparkle } from './icons'

export default function Footer() {
  return (
    <footer className="footer">
      <div className="footer__inner">
        <div className="footer__brand">
          <span className="n">Handify</span>
          <Sparkle className="brand__star" />
        </div>
        <p className="footer__tag">Inclusive Shopping Expirience</p>
      </div>
    </footer>
  )
}
