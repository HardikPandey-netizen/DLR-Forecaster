import React, { useRef } from 'react';
import { LineChart, Line, ResponsiveContainer, YAxis, XAxis, Tooltip, CartesianGrid } from 'recharts'; // Using LineChart now
import { useAmpacityStream } from '../hooks/useAmpacityStream';
import { Activity, ShieldCheck, AlertTriangle } from 'lucide-react';

const CustomTempTooltip = ({ active, payload }) => {
  if (active && payload && payload.length) {
    const cleanTemp = payload.find(p => p.dataKey === 'clean')?.value;
    const attackedTemp = payload.find(p => p.dataKey === 'attacked')?.value;

    return (
      <div className="bg-[#0B0E14] border border-gray-700 p-2 rounded-md shadow-lg text-xs text-white">
        <p className="font-bold text-blue-400">Clean Temp: {cleanTemp?.toFixed(1)}°C</p>
        {attackedTemp && attackedTemp !== cleanTemp && (
          <p className="font-bold text-red-400">Attacked Temp: {attackedTemp?.toFixed(1)}°C</p>
        )}
      </div>
    );
  }
  return null;
};


const TemperatureMonitor = ({ mode }) => {
  const { data: fullHistory } = useAmpacityStream();
  
  // Show last 100 points for a clear view of the attack pattern
  const history = fullHistory ? fullHistory.slice(-100) : [];
  const latest = history[history.length - 1];

  // Safe access to debug info (fallback if backend hasn't updated yet)
  const cleanTemp = latest?.debug_info?.clean_temp ?? latest?.input_features?.temp ?? 0;
  const attackedTemp = latest?.debug_info?.attacked_temp ?? latest?.input_features?.temp ?? 0;
  
  // Calculate the noise injected
  const noise = (attackedTemp - cleanTemp).toFixed(2);
  const isAttacked = Math.abs(attackedTemp - cleanTemp) > 0.1; // Check for a significant difference

  // Session Lock for Y-Axis (Prevents jumping)
  const yDomain = useRef({ min: Infinity, max: -Infinity });
  history.forEach(d => {
    const c = d.debug_info?.clean_temp ?? 0;
    const a = d.debug_info?.attacked_temp ?? 0;
    yDomain.current.min = Math.min(yDomain.current.min, c, a);
    yDomain.current.max = Math.max(yDomain.current.max, c, a);
  });

  const finalMin = Math.floor(yDomain.current.min - 2);
  const finalMax = Math.ceil(yDomain.current.max + 2);

  // Map data for Recharts, ensuring both clean and attacked temps are present
  const chartData = history.map((d, i) => ({
    index: i,
    clean: d.debug_info?.clean_temp ?? d.input_features?.temp ?? 0,
    attacked: d.debug_info?.attacked_temp ?? d.input_features?.temp ?? 0,
  }));

  return (
    <div className={`rounded-xl p-4 border shadow-lg transition-all duration-500 relative overflow-hidden ${
      isAttacked ? 'bg-red-900/10 border-red-500/30' : 'bg-[#151A25] border-gray-800/50'
    }`}>
      
      {/* Header Stats */}
      <div className="flex justify-between items-start mb-2 z-10 relative">
        <div className="flex items-center gap-3">
          <div className={`p-2 rounded-full ${isAttacked ? 'bg-red-500/20' : 'bg-green-500/20'}`}>
             {isAttacked ? <AlertTriangle size={20} className="text-red-500 animate-pulse"/> : <ShieldCheck size={20} className="text-green-500"/>}
          </div>
          <div>
            <h3 className="text-sm font-bold text-gray-200">Temperature Sensor</h3>
            <p className="text-xs text-gray-500">Real-time integrity check</p>
          </div>
        </div>

        <div className="text-right">
          <div className="flex items-baseline justify-end gap-2">
             <span className="text-xs text-gray-500">Clean:</span>
             <span className="text-lg font-mono text-blue-400">{cleanTemp.toFixed(1)}°C</span>
          </div>
          {isAttacked && ( // Only show attacked info if there's an actual attack
            <div className="flex items-baseline justify-end gap-2">
               <span className="text-xs text-gray-500">Attacked:</span>
               <span className="text-lg font-bold font-mono text-red-500">{attackedTemp.toFixed(1)}°C</span>
               <span className="text-xs bg-red-900 text-red-200 px-1 rounded">
                 {noise > 0 ? '+' : ''}{noise}
               </span>
            </div>
          )}
        </div>
      </div>

      {/* Mini Graph */}
      <div className="h-24 w-full mt-2">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ left: -10, right: 0, top: 0, bottom: 0 }}> {/* Use LineChart */}
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" vertical={false} />
            <YAxis domain={[finalMin, finalMax]} hide={true} />
            <XAxis dataKey="index" hide={true} />
            <Tooltip content={<CustomTempTooltip />} />
            
            {/* 1. Clean Temp (Blue Line) */}
            <Line 
              type="natural" 
              dataKey="clean" 
              stroke="#60a5fa" 
              strokeWidth={2} 
              dot={false} 
              isAnimationActive={false} 
            />

            {/* 2. Attacked Temp (Red Line) */}
            {/* Only render the red line if there's an active attack or historical attack */}
            <Line 
              type="natural" 
              dataKey="attacked" 
              stroke={isAttacked ? "#ef4444" : "#60a5fa"} // If not attacked, make it blue to overlap
              strokeWidth={isAttacked ? 2 : 1.5} // Slightly thinner when overlapped
              dot={false} 
              isAnimationActive={false} 
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

export default TemperatureMonitor;