import React from "react";
import FileUploader from "./components/FileUploader";
import "./App.css";
import logo from "./assets/logo.png"; // 👈 put your logo file here (e.g. /src/assets/logo.png)

function App() {
  return (
    <div className="App">
      <header className="app-header">
        <img src={logo} alt="Phytoclass Logo" className="app-logo" />
        <h1>SIVIM Relevé IA Classifier</h1>
      </header>
      <main className="app-main">
        <FileUploader />
      </main>
    </div>
  );
}

export default App;
