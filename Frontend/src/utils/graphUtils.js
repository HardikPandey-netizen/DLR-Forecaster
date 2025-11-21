// Maps an array of numbers to an SVG path string
// data: array of numbers
// width/height: dimensions of the SVG container
export const generateSmoothPath = (data, width, height) => {
  if (!data || data.length === 0) return "";

  // 1. Find min and max to scale the graph vertically
  const min = Math.min(...data) * 0.995; // Add tiny padding
  const max = Math.max(...data) * 1.005;
  const range = max - min || 1;

  // 2. Calculate coordinates for each point
  const points = data.map((val, index) => {
    const x = (index / (data.length - 1)) * width;
    // Invert Y because SVG 0 is at the top
    const y = height - ((val - min) / range) * height; 
    return `${x},${y}`;
  });

  // 3. Join points into a path command
  return `M ${points.join(" L ")}`;
};