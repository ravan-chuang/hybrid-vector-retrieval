import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.jsx'
import SQLServerApp from './SQLServerApp.jsx'
import './index.css'

const isSQLServer =
  import.meta.env.VITE_BACKEND === 'sqlserver'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    {isSQLServer ? <SQLServerApp /> : <App />}
  </React.StrictMode>,
)
