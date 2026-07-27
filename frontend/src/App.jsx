import React from "react";
import { Routes, Route } from "react-router-dom";
import NavBar from "./components/NavBar";
import Dashboard from "./pages/Dashboard";
import Predict from "./pages/Predict";

export default function App() {
  return (
    <>
      <NavBar />
      <main className="min-h-[calc(100vh-73px)]">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/predict" element={<Predict />} />
        </Routes>
      </main>
    </>
  );
}
