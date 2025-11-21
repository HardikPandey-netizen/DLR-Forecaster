import React from 'react';
import { useAmpacityStream } from '../hooks/useAmpacityStream';
import { useDashboard } from '../context/DashboardContext';

const MetricCard = ({ title, value, unit, color }) => (
  <div className="bg-[#151A25] rounded-xl p-5 flex flex-col justify-between h-full min-h-[120px] border border-gray-800/50 shadow-lg">
    <h3 className="text-gray-400 text-md font-bold">{title}</h3>
    <div>
      <span className="text-6xl font-light" style={{ color: color || 'white' }}>{value}</span>
      {unit && <span className="text-xl text-gray-400 ml-2">{unit}</span>}
    </div>
  </div>
);

const LeftCard = () => {
  const { data } = useAmpacityStream();
  const { activeModel } = useDashboard(); 
  
  const latest = (data && data.length > 0) ? data[data.length - 1] : null;

  // SAFETY CHECK: Prevent crash if data hasn't arrived
  if (!latest || !latest.predictions) {
    return <div className="text-gray-500 p-4">Loading Metrics...</div>;
  }

  // Safe access
  const predValue = latest.predictions[activeModel.id] 
    ? latest.predictions[activeModel.id].toFixed(0) 
    : "--";

  return (
    <div className="flex flex-col gap-4 h-full">
      <MetricCard title="Actual Ampacity" value={latest.actual_ampacity.toFixed(0)} unit="A" />
      
      {/* Dynamic Card */}
      <MetricCard 
        title={`Predicted (${activeModel.label})`} 
        value={predValue} 
        unit="A" 
        color={activeModel.color} 
      />

      <MetricCard title="Line Temperature" value={latest.input_features?.temp?.toFixed(1)} unit="°C" />
      <MetricCard title="GHI" value={latest.input_features?.ghi?.toFixed(0)} unit="W/m²" />
    </div>
  );
};

export default LeftCard;