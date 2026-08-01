import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import StudyApp from './study/StudyApp.tsx'

// ?study=1 routes to the three-condition study shell (server/multitask_app.py);
// otherwise the original single-dominant-state demo (server/app.py) still loads
// unchanged, so neither deployment breaks the other.
const isStudy = new URLSearchParams(window.location.search).has('study')

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {isStudy ? <StudyApp /> : <App />}
  </StrictMode>,
)
