// frontend/src/components/FileUploader.js
import React, { useState } from "react";
import axios from "axios";

export default function FileUploader() {
  const [file, setFile] = useState(null);
  const [region, setRegion] = useState("");
  const [targetType, setTargetType] = useState("association_10");
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);

  // Interpretability state
  const [interpreting, setInterpreting] = useState(false);
  const [steps, setSteps] = useState(10); // IG steps
  const [topN, setTopN] = useState(10);   // how many top features to plot
  const API_BASE = process.env.REACT_APP_API_BASE || "http://localhost:8000";

  const TARGET_LABELS = {
    association_10: "Association",
    association: "Association",
    habitat: "Habitat",
    aliance: "Aliance",
  };

  const TARGETS_BY_REGION = {
    catalunya_arago: ["association_10", "habitat", "aliance"],
    andalucia: ["association_10", "aliance"],
    balears: ["association_10", "aliance"],
    canaries: ["association_10", "aliance"],
    euskadi_navarra_rioja: ["association_10", "aliance"],
    extremadura_castilla_mancha: ["association_10", "aliance"],
    madrid_castilla_leon: ["association_10", "aliance"],
    pirineus: ["association_10", "aliance"],
    portugal: ["association_10", "aliance"],
    valencia_murcia: ["association_10", "aliance"],
    galicia_asturias_cantabria: ["association_10", "aliance"],
    iberia: ["association_10", "aliance"],
  };

  // -------------------------
  // Upload & Predict handler
  // -------------------------
  const handleUpload = async (e) => {
    e.preventDefault();
    if (!file || !region || !targetType) {
      alert("Please select a region, target type and upload a file.");
      return;
    }

    setLoading(true);
    setResults([]);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("region", region);
      fd.append("target_type", targetType);

      const res = await axios.post(`${process.env.REACT_APP_API_URL}/predict`, fd, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 120000,
      });

      // Save the predictions exactly as returned
      setResults(res.data.predictions || []);
    } catch (err) {
      console.error(err);
      alert("Prediction failed: " + (err.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
    }
  };

  // -------------------------
  // CSV download (client side)
  // -------------------------
  const downloadCSV = () => {
    if (!results || results.length === 0) {
      alert("No results to download.");
      return;
    }

    const header = ["Releve ID,Prediction Code,Readable Name,Top1 Probability,Top3"];
    const rows = results.map((r) => {
      const mainPrediction = r.top_3?.[0]?.label ?? r.association ?? r.habitat ?? "N/A";
      const readableName = r.name ?? r.top_3?.[0]?.name ?? "N/A";
      const top1Prob = r.top_1_probability ?? "N/A";

      const top3Str = (r.top_3 || [])
        .map((t) => {
          const label = t.label ?? "N/A";
          const name = t.name ?? "";
          return name ? `${label} (${t.probability})` : `${label} (${t.probability})`;
        })
        .join("; ");

      // Escape fields safely
      return `${JSON.stringify(r.releve_id)},${JSON.stringify(mainPrediction)},${JSON.stringify(readableName)},${JSON.stringify(top1Prob)},"${top3Str}"`;
    });

    const csv = header.concat(rows).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${region}_${targetType}_predictions.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  // -------------------------
  // Download interpretability ZIP (calls /interpret)
  // -------------------------
  const downloadInterpretabilityZip = async () => {
    if (!file || !region || !targetType) {
      alert("Please select a file, region and target type first.");
      return;
    }

    if (!window.confirm("Interpretability may take time. Proceed?")) return;

    setInterpreting(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("region", region);
      fd.append("target_type", targetType);
      fd.append("steps", String(steps));
      fd.append("top_n", String(topN));

      const resp = await fetch(`${process.env.REACT_APP_API_URL}/interpret`, {
        method: "POST",
        body: fd,
      });

      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(errText || `Server error: ${resp.status}`);
      }

      const blob = await resp.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${region}_${targetType}_interpretability.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      console.error("Interpretability error:", err);
      alert("Interpretability failed: " + (err.message || err));
    } finally {
      setInterpreting(false);
    }
  };

  // -------------------------
  // Render
  // -------------------------
  return (
    <div className="container mt-5">
      <form onSubmit={handleUpload}>
        <div className="row gx-3 gy-2 align-items-center">
          <div className="col-auto" style={{ minWidth: 240 }}>
            <label className="form-label">Region</label>
            <select
              value={region}
              onChange={(e) => {
                const nextRegion = e.target.value;
                setRegion(nextRegion);
                const allowedTargets = TARGETS_BY_REGION[nextRegion] || [];
                if (allowedTargets.length > 0 && !allowedTargets.includes(targetType)) {
                  setTargetType(allowedTargets[0]);
                }
              }}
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
              <option value="galicia_asturias_cantabria">Galicia–Asturias–Cantabria</option>
              <option value="iberia">Global Model Spain</option>
            </select>
          </div>

          <div className="col-auto" style={{ minWidth: 260 }}>
            <label className="form-label">Target</label>
            <select
              value={targetType}
              onChange={(e) => setTargetType(e.target.value)}
              className="form-select"
            >
              <option value="">Select target</option>
              {(TARGETS_BY_REGION[region] || []).map((target) => (
                <option key={target} value={target}>
                  {TARGET_LABELS[target] || target}
                </option>
              ))}
            </select>
          </div>

          <div className="col-auto" style={{ minWidth: 260 }}>
            <label className="form-label">Upload .txt</label>
            <input
              type="file"
              accept=".txt,.csv"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="form-control"
            />
          </div>

          <div className="col-auto d-flex align-items-end" style={{ gap: "8px" }}>
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? "Predicting..." : "Upload and Predict"}
            </button>

            {results.length > 0 && (
              <button type="button" className="btn btn-success" onClick={downloadCSV}>
                Download CSV
              </button>
            )}
          </div>

          {/* Interpretability controls beside the main buttons */}
          <div className="col-auto d-flex align-items-end" style={{ gap: "8px", marginLeft: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <label className="form-label mb-0">IG steps</label>
              <input
                type="number"
                min="1"
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                className="form-control form-control-sm"
                style={{ width: 80 }}
              />
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <label className="form-label mb-0">Top N</label>
              <input
                type="number"
                min="1"
                value={topN}
                onChange={(e) => setTopN(Number(e.target.value))}
                className="form-control form-control-sm"
                style={{ width: 80 }}
              />
            </div>

            <button
              type="button"
              className="btn btn-outline-success"
              onClick={downloadInterpretabilityZip}
              disabled={interpreting || !file || !region || !targetType}
            >
              {interpreting ? "Running interpretability..." : "Download Interpretability"}
            </button>
          </div>
        </div>
      </form>

      {/* Results card */}
      {results.length > 0 && (
        <div className="card mt-4">
          <div className="card-header bg-success text-white">Predictions</div>
          <div className="card-body">
            <div style={{ overflowX: "auto" }}>
              <table className="table table-striped">
                <thead>
                  <tr>
                    <th>Releve ID</th>
                    <th>Prediction Code</th>
                    <th>Readable Name</th>
                    <th>Top 1 Probability</th>
                    <th>Top 3</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.releve_id}>
                      <td>{r.releve_id}</td>
                      <td>{r.top_3?.[0]?.label ?? r.association ?? r.habitat ?? "N/A"}</td>
                      <td>{r.name}</td>
                      <td>{r.top_1_probability ?? "N/A"}</td>
                      <td>
                        {(r.top_3 || []).map((t, i) => (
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
        </div>
      )}
    </div>
  );
}
