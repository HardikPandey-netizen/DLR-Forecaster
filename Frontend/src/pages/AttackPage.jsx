import React, { useState } from 'react';
import CentreGraph from '../components/CentreGraph'; 
import TemperatureMonitor from '../components/TemperatureMonitor'; // Import the new component
import { AlertTriangle, Zap, ShieldCheck, AlertOctagon } from 'lucide-react';

const AttackPage = () => {
  const [mode, setMode] = useState('None'); 
  const [epsilon, setEpsilon] = useState(1.0);
  const [contamination, setContamination] = useState(20);
  const [isApplying, setIsApplying] = useState(false);

  const applyAttack = async () => {
    setIsApplying(true);
    try {
      await fetch('http://localhost:8000/api/set-attack', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode: mode,
          epsilon: parseFloat(epsilon),
          contamination: parseInt(contamination)
        })
      });
      setTimeout(() => setIsApplying(false), 600);
    } catch (error) {
      console.error("Failed to set attack", error);
      setIsApplying(false);
    }
  };

  const resetAttack = async () => {
    setMode('None');
    setEpsilon(0);
    setContamination(0);
    await fetch('http://localhost:8000/api/set-attack', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: 'None', epsilon: 0.0, contamination: 0 })
    });
  };

  return (
    <div className="p-6 h-full grid grid-cols-12 gap-6">
      
      {/* LEFT COLUMN: CONTROLS (Same as before) */}
      <div className="col-span-12 md:col-span-4 lg:col-span-3 h-full flex flex-col gap-6">
        {/* Header */}
        <div className="bg-[#151A25] border border-red-900/30 p-6 rounded-xl shadow-lg relative overflow-hidden">
          <div className="absolute top-0 right-0 p-4 opacity-10">
            <AlertOctagon size={100} className="text-red-500" />
          </div>
          <div className="flex items-center gap-3 mb-2 relative z-10">
            <AlertTriangle className="text-red-500" size={24} />
            <h1 className="text-xl font-bold text-white">Adversarial Sim</h1>
          </div>
          <p className="text-gray-400 text-xs relative z-10 leading-relaxed">
            Inject synthetic noise into the Temperature sensor to fool the AI. 
            Observe how <b>EAT models</b> resist while standard models fail.
          </p>
        </div>

        {/* Controls */}
        <div className="bg-[#151A25] border border-gray-800/50 p-6 rounded-xl shadow-lg flex-1 flex flex-col gap-8">
          {/* ... (Same slider code as previous response) ... */}
          <div>
            <label className="block text-xs font-bold text-gray-500 uppercase tracking-wider mb-3">Attack Method</label>
            <div className="grid grid-cols-3 gap-2">
              {['None', 'FGSM', 'BIM'].map((m) => (
                <button
                  key={m}
                  onClick={() => setMode(m)}
                  className={`py-2 text-xs font-bold rounded-lg transition-all border ${
                    mode === m 
                      ? 'bg-red-600 border-red-500 text-white shadow-[0_0_15px_rgba(220,38,38,0.4)] transform scale-105' 
                      : 'bg-[#0B0E14] border-gray-700 text-gray-500 hover:text-gray-300 hover:border-gray-500'
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>
          
          {/* Sliders and Buttons (Add them here if you need the full block again, or copy from previous step) */}
          {/* For brevity, assume sliders are here as provided in previous step */}
          <div>
             <label className="text-xs text-gray-400">Epsilon</label>
             <input type="range" min="0" max="5" step="0.1" value={epsilon} onChange={e=>setEpsilon(e.target.value)} className="w-full h-2 bg-gray-800 rounded-lg appearance-none cursor-pointer accent-red-500"/>
          </div>
          <div>
             <label className="text-xs text-gray-400">Contamination</label>
             <input type="range" min="0" max="100" step="5" value={contamination} onChange={e=>setContamination(e.target.value)} className="w-full h-2 bg-gray-800 rounded-lg appearance-none cursor-pointer accent-red-500"/>
          </div>

           <div className="mt-auto flex flex-col gap-3">
            <button onClick={applyAttack} className="w-full py-3 rounded-lg font-bold text-sm bg-gradient-to-r from-red-600 to-orange-600 text-white shadow-lg flex items-center justify-center gap-2">
               <Zap size={16} /> EXECUTE ATTACK
            </button>
            <button onClick={resetAttack} className="w-full py-3 rounded-lg font-bold text-sm text-gray-400 bg-[#0B0E14] border border-gray-700 hover:text-white flex items-center justify-center gap-2">
               <ShieldCheck size={16} /> Reset
            </button>
          </div>
        </div>
      </div>

      {/* RIGHT COLUMN: VISUALIZATION */}
      <div className="col-span-12 md:col-span-8 lg:col-span-9 h-full flex flex-col gap-4">
        
        {/* 1. NEW TEMPERATURE MONITOR (Replaces old Status Bar) */}
        {/* This visualizes the attack in real-time (Blue vs Red Line) */}
        <TemperatureMonitor mode={mode} />

        {/* 2. MAIN GRAPH (Shows Ampacity impact) */}
        <div className="flex-1 min-h-0 border border-gray-800/50 rounded-xl overflow-hidden shadow-xl">
            <CentreGraph />
        </div>
      </div>

    </div>
  );
};

export default AttackPage;