import React from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import AnalysisPage from './pages/AnalysisPage';
import './styles/global.css';

export default function App() {
  return (
    <BrowserRouter>
      <Toaster
        position="bottom-right"
        toastOptions={{
          style: {
            background: '#161921',
            color: '#F0EBE0',
            border: '1px solid rgba(201,168,76,0.25)',
            fontFamily: "'DM Sans', sans-serif",
            fontSize: 14,
          },
        }}
      />
      <Routes>
        <Route path="/" element={<AnalysisPage />} />
        <Route path="/app" element={<AnalysisPage />} />
      </Routes>
    </BrowserRouter>
  );
}
