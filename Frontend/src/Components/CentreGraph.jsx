import React, { useState, useRef } from 'react';
import { AreaChart, Area, Line, ResponsiveContainer, YAxis, XAxis, Tooltip, CartesianGrid } from 'recharts';
import { useAmpacityStream } from '../hooks/useAmpacityStream';
import { useDashboard } from '../context/DashboardContext'; 

// --- HELPER: Downsample Data ---
// This takes a huge array (2000 points) and returns a smaller representative array (e.g. 300 points)
// keeping the overall shape but removing the "noise" that fills the graph.
const downsampleData = (data, threshold) => {
  if (data.length <= threshold) return data;
  const step = Math.ceil(data.length / threshold);
  return data.filter((_, index) => index % step === 0);
};

const CentreGraph = () => {
  const [activeTime, setActiveTime] = useState('Live');
  const { data: fullHistory } = useAmpacityStream(); 
  const { activeModel } = useDashboard(); 

  const yDomain = useRef({ min: Infinity, max: -Infinity });

  // --- ZOOM LOGIC ---
  const getPointsToShow = () => {
    if (activeTime === 'Live') return 50;   // Keep Live exactly as it was
    if (activeTime === '24hr') return 2000; // Grab full history for 24hr
    return 50;
  };

  if (!fullHistory || fullHistory.length < 2) {
    return (
      <div className="bg-[#151A25] rounded-xl p-6 border border-gray-800/50 h-full flex items-center justify-center">
        <span className="text-gray-500 animate-pulse">Initializing Stream...</span>
      </div>
    );
  }

  const latest = fullHistory[fullHistory.length - 1];

  // 1. SLICE THE DATA
  const pointsToShow = getPointsToShow();
  let visibleHistory = fullHistory.slice(-pointsToShow);

  // 2. APPLY FIX: DOWNSAMPLE ONLY FOR 24HR
  // If we are in 24hr mode, we thin the data down to 300 points.
  // This stops it from looking like a solid block of color.
  if (activeTime === '24hr') {
    visibleHistory = downsampleData(visibleHistory, 300);
  }

  // 3. Update Domain Logic (Based on the thinned data)
  visibleHistory.forEach(d => {
    const vals = [d.actual_ampacity, ...Object.values(d.predictions)];
    const localMin = Math.min(...vals);
    const localMax = Math.max(...vals);
    if (localMin < yDomain.current.min) yDomain.current.min = localMin;
    if (localMax > yDomain.current.max) yDomain.current.max = localMax;
  });

  const finalMin = Math.floor(yDomain.current.min - 50);
  const finalMax = Math.ceil(yDomain.current.max + 50);

  // 4. Map Data
  const chartData = visibleHistory.map((d, i) => ({
    index: i,
    actual: d.actual_ampacity,
    predicted: d.predictions[activeModel.id],
  }));

  const rawPred = latest.predictions[activeModel.id];
  const currentVal = rawPred ? rawPred.toFixed(0) : "0";
  const diff = rawPred 
    ? ((rawPred - latest.actual_ampacity) / latest.actual_ampacity * 100).toFixed(2)
    : "0.00";

  return (
    <div className="bg-[#151A25] rounded-xl p-6 border border-gray-800/50 shadow-lg h-full flex flex-col transition-all duration-500">
      <div className="flex justify-between items-start mb-2">
        <div>
          <h2 className="text-gray-400 text-sm mb-1">{activeModel.label}</h2>
          <div className="flex items-baseline gap-3">
            <span className="text-4xl font-light text-white">{currentVal} A</span>
            <span className={`text-sm font-medium ${Number(diff) > 0 ? 'text-green-500' : 'text-red-500'}`}>
              {Number(diff) > 0 ? '+' : ''}{diff}% vs Actual
            </span>
          </div>
        </div>
        
        <div className="bg-[#0B0E14] rounded-lg p-1 flex gap-1">
           {['Live', '24hr'].map((tf) => (
            <button
              key={tf}
              onClick={() => setActiveTime(tf)}
              className={`px-3 py-1 text-xs rounded-md transition-all ${
                activeTime === tf 
                  ? 'bg-gray-700 text-white shadow-sm' 
                  : 'text-gray-400 hover:text-gray-200'
              }`}
            >
              {tf}
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 w-full min-h-0">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} margin={{ left: 0, right: 0, top: 10, bottom: 0 }}>
            <defs>
              <linearGradient id="dynamicGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={activeModel.color} stopOpacity={0.3}/>
                <stop offset="95%" stopColor={activeModel.color} stopOpacity={0}/>
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" vertical={false} />
            
            <YAxis domain={[finalMin, finalMax]} hide={true} />
            <XAxis dataKey="index" hide={true} />
            <Tooltip contentStyle={{ backgroundColor: '#0B0E14', border: '1px solid #374151' }} itemStyle={{ color: '#fff' }} labelStyle={{ display: 'none' }}/>

            <Line 
              type="natural" 
              dataKey="actual" 
              stroke="#6b7280" 
              strokeWidth={1.5} 
              strokeDasharray="5 5" 
              dot={false} 
              isAnimationActive={false} 
            />
            
            <Area 
              type="natural" 
              dataKey="predicted" 
              stroke={activeModel.color} 
              strokeWidth={2} 
              fillOpacity={1} 
              fill="url(#dynamicGrad)" 
              isAnimationActive={false} 
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

export default CentreGraph;