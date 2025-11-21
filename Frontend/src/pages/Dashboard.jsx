import React from 'react';
import LeftCard from '../components/LeftCard';
import CentreGraph from '../components/CentreGraph';
import RightGraph from '../components/RightGraph';

const Dashboard = () => {
  return (
    <div className="p-6 h-full">
      <div className="grid grid-cols-12 gap-6 h-full">
        <div className="col-span-12 md:col-span-3 lg:col-span-2 h-full">
          <LeftCard />
        </div>
        <div className="col-span-12 md:col-span-6 lg:col-span-8 h-full">
          <CentreGraph />
        </div>
        <div className="col-span-12 md:col-span-3 lg:col-span-2 h-full">
          <RightGraph />
        </div>
      </div>
    </div>
  );
};

export default Dashboard;