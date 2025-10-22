import React, { useState } from "react";
import axios from "axios";

const FileUploader = () => {
  const [file, setFile] = useState(null);
  const [region, setRegion] = useState("");
  const [targetType, setTargetType] = useState("association");
  const [results, setResults] = useState([]);

  const handleUpload = async (e) => {
    e.preventDefault();
    
    if (!file || !region || !targetType) {
        alert("Please select a file, region, and target type.");
        return;
    }

    // 1️⃣ Prepare the form data
    const formData = new FormData();
    formData.append("file", file);
    formData.append("region", region);
    formData.append("target_type", targetType);

    try {
        // 2️⃣ Send request to FastAPI and store results
        const response = await axios.post(`${process.env.REACT_APP_API_URL}/predict`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
        });

        // 3️⃣ Save API response exactly as returned
        setResults(response.data.predictions);

    } catch (err) {
        alert("Error: " + (err.response?.data?.detail || err.message));
    }
};


    const downloadCSV = () => {
    const headers = ["Releve ID,Prediction,Top1 Probability,Top3"];
    const rows = results.map((r) =>
        `${r.releve_id},${r.top_3?.[0]?.label},${r.top_1_probability},"${r.top_3
        .map((t) => `${t.label} (${t.probability})`)
        .join("; ")}"`
    );
    const blob = new Blob([headers.concat(rows).join("\n")], { type: "text/csv" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "predictions.csv";
    link.click();
};



  return (
  <div className="container mt-5">
    {/* <h2>Phytosociological Association Classifier</h2> */}

    <form onSubmit={handleUpload}>
        <div className="mb-3">
            <label>Select region:</label>
            <select
            value={region}
            onChange={(e) => setRegion(e.target.value)}
            className="form-select"
            >
            <option value="">Select Region</option>
            <option value="catalunya_arago">Catalunya–Aragó</option>
            <option value="andalucia">Andalucía</option>
            <option value="balears">Balears</option>
            <option value="canaries">Canaries</option>
            <option value="euskadi_navarra_rioja">Euskadi–Navarra–Rioja</option>
            <option value="extremadura_castilla_mancha">Extremadura–Castilla Mancha</option>
            <option value="madrid_castilla_leon">Madrid–Castilla León</option>
            <option value="pirineus">Pirineus</option>
            <option value="portugal">Portugal</option>
            <option value="valencia_murcia">Valencia–Murcia</option>
            </select>
        </div>

        <div className="mb-3">
            <input
            type="file"
            accept=".txt"
            onChange={(e) => setFile(e.target.files[0])}
            className="form-control"
            />
        </div>

        {/* Buttons wrapped in a flex div */}
        <div className="d-flex gap-2 mb-3">
            <button type="submit" className="btn btn-primary">
            Upload and Predict
            </button>

            {results.length > 0 && (
            <button
                type="button"
                onClick={downloadCSV}
                className="btn btn-success"
            >
                Download CSV
            </button>
            )}
        </div>
        </form>


{/* 👇 Replace your existing table with the card */}
    {results.length > 0 && (
      <div className="card mt-4">
        <div className="card-header bg-success text-white">
          Predictions
        </div>
        <div className="card-body">
          <table className="table table-striped">
            <thead>
              <tr>
                <th>Releve ID</th>
                <th>Prediction</th>
                <th>Top 1 Probability</th>
                <th>Top 3</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r) => (
                <tr key={r.releve_id}>
                  <td>{r.releve_id}</td>
                  <td>{r.top_3?.[0]?.label ?? "N/A"}</td>
                  <td>{r.top_1_probability ?? "N/A"}</td>
                  <td>
                    {r.top_3.map((t, i) => (
                      <div key={i}>
                        {t.label} ({t.probability})
                      </div>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>


        </div>
      </div>
    )}
  </div>
);
};
export default FileUploader;
