import React, { useState, useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Bell, Moon, LogOut, X, AlertTriangle, ShieldCheck } from 'lucide-react'; 
import { useAmpacityStream } from '../hooks/useAmpacityStream';

const NavBar = () => {
  const location = useLocation();
  const { data: history } = useAmpacityStream();
  
  // --- STATE FOR MODAL & NOTIFICATIONS ---
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [notifCount, setNotifCount] = useState(0);
  const [alerts, setAlerts] = useState([]);

  const latest = history && history.length > 0 ? history[history.length - 1] : null;
  
  // --- ATTACK DETECTION LOGIC ---
  useEffect(() => {
    if (!latest) return;

    const clean = latest.debug_info?.clean_temp || 0;
    const attacked = latest.debug_info?.attacked_temp || 0;
    const diff = Math.abs(attacked - clean);

    // If an attack is detected (diff > 0.1)
    if (diff > 0.1) {
      // Increment badge count
      setNotifCount((prev) => prev + 1);
      
      // Add a new alert to the list (keep last 10)
      const newAlert = {
        id: Date.now(),
        time: new Date().toLocaleTimeString(),
        message: `Sensor Deviation Detected: +${diff.toFixed(2)}°C`,
        type: 'danger'
      };
      
      setAlerts((prev) => [newAlert, ...prev].slice(0, 10));
    }
  }, [latest]); // Runs every time new data arrives

  // Clear notifications when modal is opened (Optional - mimicking WhatsApp)
  const handleOpenModal = () => {
    setIsModalOpen(true);
    // Uncomment below if you want to clear count immediately on click
    // setNotifCount(0); 
  };

  const handleClearNotifications = () => {
    setNotifCount(0);
    setAlerts([]);
  };

  const isActive = (path) => location.pathname === path 
    ? "text-blue-500 border-b-2 border-blue-500" 
    : "text-gray-400 hover:text-white";

  return (
    <>
      <nav className="w-full bg-[#0B0E14] border-b border-gray-800 px-6 py-3 flex items-center justify-between text-white h-[64px] relative z-50">
        {/* Left: Logo */}
        <div className="flex items-center gap-8">
          <div className="flex items-center gap-3">
            <div className="w-6 h-6 bg-blue-600 transform rotate-45 rounded-sm flex items-center justify-center">
              <div className="w-2 h-2 bg-white rounded-full"></div>
            </div>
            <h1 className="font-bold text-lg tracking-wide">DLR Forecaster</h1>
          </div>

          <div className="flex items-center gap-6 ml-4">
            <Link to="/" className={`pb-1 px-1 text-sm font-medium transition-colors ${isActive('/')}`}>
              Predictions
            </Link>
            <Link to="/attack" className={`pb-1 px-1 text-sm font-medium transition-colors ${isActive('/attack')}`}>
              Attack Simulation
            </Link>
          </div>
        </div>

        {/* Right: Icons */}
        <div className="flex items-center gap-5 text-gray-400">
          <span className="text-sm font-medium text-gray-300">Admin</span>
          
          {/* --- NOTIFICATION BELL --- */}
          <button 
            onClick={handleOpenModal}
            className="relative hover:text-white transition-colors p-1"
          >
            <Bell size={20} />
            
            {/* WHATSAPP STYLE BADGE */}
            {notifCount > 0 && (
              <div className="absolute -top-1 -right-1 bg-blue-500 text-white text-[10px] font-bold w-4 h-4 flex items-center justify-center rounded-full shadow-sm animate-bounce-short">
                {notifCount > 9 ? '9+' : notifCount}
              </div>
            )}
          </button>

          <button className="hover:text-white transition-colors"><Moon size={20} /></button>
          <button className="hover:text-white transition-colors"><LogOut size={20} /></button>
          <div className="w-8 h-8 rounded-full bg-orange-200 flex items-center justify-center border border-gray-600">
            <span className="text-orange-800 font-bold text-xs">JD</span>
          </div>
        </div>
      </nav>

      {/* ================= SIDE MODAL (SLIDE-OVER) ================= */}
      
      {/* Backdrop (Dark overlay) */}
      {isModalOpen && (
        <div 
          className="fixed inset-0 bg-black/50 z-[60] backdrop-blur-sm transition-opacity"
          onClick={() => setIsModalOpen(false)}
        />
      )}

      {/* The Drawer Panel */}
      <div className={`fixed top-0 right-0 h-full w-80 bg-[#151A25] border-l border-gray-800 shadow-2xl z-[70] transform transition-transform duration-300 ease-in-out ${isModalOpen ? 'translate-x-0' : 'translate-x-full'}`}>
        
        {/* Modal Header */}
        <div className="p-5 border-b border-gray-800 flex justify-between items-center bg-[#0B0E14]">
          <h2 className="font-bold text-white text-lg flex items-center gap-2">
            <Bell size={18} className="text-blue-500"/> Notifications
          </h2>
          <button onClick={() => setIsModalOpen(false)} className="text-gray-400 hover:text-white">
            <X size={20} />
          </button>
        </div>

        {/* Modal Content (Scrollable) */}
        <div className="p-4 overflow-y-auto h-[calc(100%-130px)]">
          {notifCount === 0 ? (
             <div className="flex flex-col items-center justify-center h-full text-gray-500 opacity-50">
                <ShieldCheck size={48} className="mb-2"/>
                <p className="text-sm">No new alerts</p>
                <p className="text-xs">System is secure</p>
             </div>
          ) : (
            <div className="space-y-3">
              {alerts.map((alert) => (
                <div key={alert.id} className="bg-red-500/10 border border-red-500/20 p-3 rounded-lg flex gap-3 items-start animate-in slide-in-from-right-4 fade-in duration-300">
                   <div className="mt-1 min-w-[20px]"><AlertTriangle size={16} className="text-red-500" /></div>
                   <div>
                      <h4 className="text-white text-sm font-bold">Security Alert</h4>
                      <p className="text-gray-400 text-xs mt-1">{alert.message}</p>
                      <span className="text-[10px] text-gray-600 mt-2 block">{alert.time}</span>
                   </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Modal Footer */}
        {notifCount > 0 && (
          <div className="p-4 border-t border-gray-800 bg-[#0B0E14] absolute bottom-0 w-full">
             <button 
               onClick={handleClearNotifications}
               className="w-full py-2 bg-gray-800 hover:bg-gray-700 text-white text-sm rounded-lg transition-colors font-medium"
             >
               Mark all as read
             </button>
          </div>
        )}
      </div>
    </>
  );
};

export default NavBar;