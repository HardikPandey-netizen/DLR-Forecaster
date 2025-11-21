import React, { useRef } from 'react';
import { AreaChart, Area, Line, ResponsiveContainer, YAxis } from 'recharts';
import { useAmpacityStream } from '../hooks/useAmpacityStream';
import { useDashboard } from '../context/DashboardContext'; 

const ModelCard = ({ modelConfig, latestData, historyData, domain, onClick }) => {
  
  // Logic: Always map 'val' to the specific model's prediction
  const rawVal = latestData.predictions[modelConfig.id];
  const value = rawVal ? rawVal.toFixed(0) : "--";
  
  const chartData = historyData.map((d, i) => ({
    index: i,
    actual: d.actual_ampacity,
    val: d.predictions[modelConfig.id]
  }));

  return (
    <div 
      onClick={onClick}
      className="bg-[#151A25] rounded-xl p-4 border border-gray-800/50 shadow-lg h-full min-h-[140px] flex flex-col relative overflow-hidden group transition-colors cursor-pointer hover:border-gray-600"
    >
      <div className="z-20 relative">
        <h3 className="text-gray-400 group-hover:text-white text-xs font-medium mb-1 transition-colors">
          {modelConfig.label}
        </h3>
        <div className="flex items-center gap-2">
          <span className="text-2xl font-light text-white">{value} A</span>
        </div>
      </div>

      <div className="h-28 w-full absolute bottom-4 left-0 right-0 opacity-90 z-10">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData}>
            <defs>
              <linearGradient id={modelConfig.gradientId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={modelConfig.color} stopOpacity={0.3}/>
                <stop offset="95%" stopColor={modelConfig.color} stopOpacity={0}/>
              </linearGradient>
            </defs>

            <YAxis domain={domain} hide={true} />
            
            {/* Dashed Grey Line for Actual Reference */}
            <Line type="natural" dataKey="actual" stroke="#6b7280" strokeWidth={1.5} strokeDasharray="3 3" dot={false} isAnimationActive={false} />

            {/* The Main Area Graph for Model Prediction */}
            <Area 
              type="natural" 
              dataKey="val" 
              stroke={modelConfig.color} 
              strokeWidth={1.5} 
              fillOpacity={1} 
              fill={`url(#${modelConfig.gradientId})`} 
              isAnimationActive={false} 
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

const RightGraph = () => {
  const { data: history } = useAmpacityStream();
  const { sideModels, setActiveModelKey } = useDashboard();
  
  if (!history || history.length === 0) return <div className="text-gray-500 text-xs">Loading...</div>;

  const latest = history[history.length - 1];

  // --- 1. SLICE FOR LIVE VIEW ---
  const visibleHistory = history.slice(-50);

  // --- 2. CALCULATE DOMAIN ---
  let min = Infinity;
  let max = -Infinity;

  visibleHistory.forEach(d => {
    const vals = [d.actual_ampacity, ...Object.values(d.predictions)];
    const localMin = Math.min(...vals);
    const localMax = Math.max(...vals);
    if (localMin < min) min = localMin;
    if (localMax > max) max = localMax;
  });

  const finalMin = Math.floor(min - 50);
  const finalMax = Math.ceil(max + 50);
  const fixedDomain = [finalMin, finalMax];

  return (
    <div className="flex flex-col gap-4 h-full">
      {/* Render ALL side models (Now includes LightGBM if not active) */}
      {sideModels.map((model) => (
        <ModelCard 
          key={model.id}
          modelConfig={model}
          latestData={latest}
          historyData={visibleHistory}
          domain={fixedDomain}
          onClick={() => setActiveModelKey(model.id)}
        />
      ))}
    </div>
  );
};

export default RightGraph;