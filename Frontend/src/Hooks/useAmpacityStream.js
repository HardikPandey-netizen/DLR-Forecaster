import { useEffect, useRef } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';

const WS_URL = 'ws://localhost:8000/ws/stream'; 
const MAX_HISTORY = 2000; 

// CONFIGURATION: How often to update the screen?
const UI_UPDATE_RATE = 2000; // 2000ms = 2 Seconds (Very readable)

export const useAmpacityStream = () => {
  const queryClient = useQueryClient();
  const queryKey = ['ampacity-stream'];
  
  // We use a Ref to store data temporarily before updating the screen
  const bufferRef = useRef([]);

  useEffect(() => {
    const socket = new WebSocket(WS_URL);

    socket.onopen = () => console.log("✅ Stream Connected");
    
    // 1. LISTEN: When data comes, just hide it in the buffer. DO NOT render yet.
    socket.onmessage = (event) => {
      try {
        const newData = JSON.parse(event.data);
        bufferRef.current.push(newData);
      } catch (e) {
        console.error("Parse error", e);
      }
    };

    // 2. TIMER: Only update the screen every 2 seconds
    const intervalId = setInterval(() => {
      if (bufferRef.current.length > 0) {
        
        // Take all data sitting in the buffer and update React Query
        const incomingData = [...bufferRef.current];
        bufferRef.current = []; // Clear buffer immediately

        queryClient.setQueryData(queryKey, (oldData = []) => {
          const updated = [...oldData, ...incomingData];
          return updated.slice(-MAX_HISTORY); 
        });
      }
    }, UI_UPDATE_RATE);

    return () => {
      socket.close();
      clearInterval(intervalId);
    };
  }, [queryClient]);

  return useQuery({
    queryKey: queryKey,
    queryFn: () => [],
    initialData: [],
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  });
};