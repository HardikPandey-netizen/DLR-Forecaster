import React, { createContext, useState, useContext } from 'react';

const DashboardContext = createContext();

// DEFINITION: These IDs must match your Backend JSON keys EXACTLY
export const MODEL_CONFIG = {
  CatBoost_EAT: { 
    id: 'CatBoost_EAT',
    label: 'Ensemble Adversarial', 
    color: '#10b981', // Emerald Green
    gradientId: 'gradGreen'
  },
  XGBoost: { 
    id: 'XGBoost',
    label: 'XGBoost Prediction', 
    color: '#3b82f6', // Blue
    gradientId: 'gradBlue'
  },
  CatBoost_Clean: { 
    id: 'CatBoost_Clean',
    label: 'CatBoost Clean', 
    color: '#f59e0b', // Amber/Orange
    gradientId: 'gradOrange'
  },
  // NEW: LightGBM Model Config
  LightGBM: {
    id: 'LightGBM',
    label: 'LightGBM Prediction',
    color: '#8b5cf6', // Violet
    gradientId: 'gradViolet'
  }
};

export const DashboardProvider = ({ children }) => {
  // Default Model
  const [activeModelKey, setActiveModelKey] = useState('CatBoost_EAT');

  const activeModel = MODEL_CONFIG[activeModelKey];

  // "Side Models" are everything EXCEPT the active one
  const sideModels = Object.values(MODEL_CONFIG).filter(m => m.id !== activeModelKey);

  return (
    <DashboardContext.Provider value={{ activeModel, sideModels, setActiveModelKey }}>
      {children}
    </DashboardContext.Provider>
  );
};

export const useDashboard = () => useContext(DashboardContext);