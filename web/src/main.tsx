import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import StudyApp from './study/StudyApp.tsx'
import { Showcase } from './showcase/Showcase.tsx'
import { LearnApp } from './learn/LearnApp.tsx'

// ?study=1 routes to the three-condition study shell (server/multitask_app.py);
// ?showcase=1 to the presentation view, which is deliberately separate from the
// study arms so its polish cannot leak into a measured condition;
// otherwise the original single-dominant-state demo (server/app.py) still loads
// unchanged, so none of the three deployments breaks the others.
const params = new URLSearchParams(window.location.search)

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {params.has('learn') ? <LearnApp />
      : params.has('showcase') ? <Showcase />
        : params.has('study') ? <StudyApp />
          : <App />}
  </StrictMode>,
)
