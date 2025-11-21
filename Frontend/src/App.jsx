import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { DashboardProvider } from './context/DashboardContext';
import NavBar from './components/NavBar';

// Pages
import Dashboard from './pages/Dashboard'; // We will move current App layout here
import AttackPage from './pages/AttackPage'; // New Page

const queryClient = new QueryClient();

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <DashboardProvider>
        <Router>
          <div className="min-h-screen bg-[#0B0E14] text-white font-sans">
            <NavBar />
            <main className="h-[calc(100vh-64px)]">
              <Routes>
                <Route path="/" element={<Dashboard />} />
                <Route path="/attack" element={<AttackPage />} />
              </Routes>
            </main>
          </div>
        </Router>
      </DashboardProvider>
    </QueryClientProvider>
  );
}

export default App;