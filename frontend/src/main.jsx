
import React, {useEffect, useState} from "react";
import {createRoot} from "react-dom/client";
import {Upload, Download, Share2, History, Image as ImageIcon, X, Loader2, Map, FileSpreadsheet} from "lucide-react";
import "./style.css";

const API = "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");
  const [earlier, setEarlier] = useState(null);
  const [later, setLater] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [network, setNetwork] = useState(null);
  const [densityGrid, setDensityGrid] = useState(null);
  const [advancedLoading, setAdvancedLoading] = useState(false);
  const [startNode, setStartNode] = useState("");
  const [endNode, setEndNode] = useState("");
  const [routeResult, setRouteResult] = useState(null);

  const loadHistory = async () => {
    try {
      const r = await fetch(`${API}/api/results`);
      const data = await r.json();
      setHistory(data.results || []);
    } catch {
      setError("Backend is not running. Start FastAPI on port 8000.");
    }
  };

  useEffect(() => { loadHistory(); }, []);

  const chooseFile = async (f) => {

  if (!f) return;

  // Clear previous results
  setFile(null);
  setPreview(null);
  setResult(null);
  setNetwork(null);
  setDensityGrid(null);
  setRouteResult(null);
  setError("");

  // Check image file
  if (!f.type.startsWith("image/")) {
    setError("Please upload a satellite image.");
    return;
  }

  setLoading(true);

  const form = new FormData();
  form.append("file", f);

  try {

    const response = await fetch(
      `${API}/api/validate`,
      {
        method: "POST",
        body: form
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail || "Invalid satellite image."
      );
    }

    // Accept valid satellite image
    setFile(f);
    setPreview(URL.createObjectURL(f));

  } catch (e) {

    setError(
      e.message === "Failed to fetch"
        ? "Cannot connect to backend."
        : e.message
    );

  } finally {

    setLoading(false);

  }
};

  const extract = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    const form = new FormData();
    form.append("file", file);

    try {
      const r = await fetch(`${API}/api/extract`, {method: "POST", body: form});
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Extraction failed");
      setResult(data);
      await loadHistory();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const compareDates = async () => {
    if (!earlier || !later) { setError("Choose both earlier and later satellite images."); return; }
    setAdvancedLoading(true); setError(""); setComparison(null);
    const form = new FormData(); form.append("earlier", earlier); form.append("later", later);
    try {
      const r = await fetch(`${API}/api/compare`, {method:"POST", body:form});
      const data = await r.json(); if (!r.ok) throw new Error(data.detail || "Comparison failed");
      setComparison(data);
    } catch(e) { setError(e.message); } finally { setAdvancedLoading(false); }
  };

  const loadAdvanced = async () => {
    if (!result) return;
    setAdvancedLoading(true); setError("");
    try {
      const [n, d] = await Promise.all([
        fetch(`${API}/api/results/${result.id}/network`).then(r=>r.json()),
        fetch(`${API}/api/results/${result.id}/density-grid?rows=5&columns=5`).then(r=>r.json())
      ]);
      if (n.detail) throw new Error(n.detail); if (d.detail) throw new Error(d.detail);
      setNetwork(n); setDensityGrid(d); setStartNode(n.nodes?.[0]?.id ?? ""); setEndNode(n.nodes?.[1]?.id ?? ""); setRouteResult(null);
    } catch(e) { setError(e.message); } finally { setAdvancedLoading(false); }
  };

  const findRoute = async () => {
    if (startNode === "" || endNode === "") return;
    try {
      const r = await fetch(`${API}/api/results/${result.id}/shortest-path`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({start_node:Number(startNode), end_node:Number(endNode)})});
      const data = await r.json(); if (!r.ok) throw new Error(data.detail || "No route found"); setRouteResult(data);
    } catch(e) { setError(e.message); setRouteResult(null); }
  };

  const share = async () => {
    if (!result) return;
    const url = `${API}${result.mask_url}`;
    try {
      if (navigator.share) {
        await navigator.share({title: "Extracted Road Network", url});
      } else {
        await navigator.clipboard.writeText(url);
        alert("Result link copied.");
      }
    } catch {}
  };

  const openHistory = (item) => {
    setResult({
      id: item.id,
      filename: item.original_name,
      mask_url: `/api/results/${item.id}/mask`,
      original_url: `/api/results/${item.id}/original`
    });
    setFile(null);
    setPreview(`${API}/api/results/${item.id}/original`);
  };

  const maskUrl = result ? `${API}${result.mask_url}` : null;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><div className="logo"><Map size={22}/></div>
          <div><h1>RoadVision AI</h1><span>Satellite Road Network Extraction</span></div>
        </div>
        <button className="historyBtn" onClick={loadHistory}><History size={18}/> Previous Images</button>
      </header>

      <main>
        <section className="hero">
          <div>
            <p className="eyebrow">CNN + U-NET</p>
            <h2>Extract road networks<br/>from satellite imagery.</h2>
            <p className="sub">Upload a satellite image and generate a clean binary road map where roads are white and other objects are black.</p>
          </div>
        </section>

        {error && <div className="error"><X size={18}/>{error}</div>}

        <section className="workspace">
          <div className="panel">
            <div className="panelHead"><h3>1. Upload Satellite Image</h3><span>JPG / PNG / TIFF</span></div>
            <label className="dropzone">
              <input type="file" accept="image/*" onChange={e=>chooseFile(e.target.files[0])}/>
              <Upload size={34}/>
              <strong>Choose image from files</strong>
              <span>or drag and drop it here</span>
            </label>

            {preview && <div className="previewWrap">
              <img src={preview} alt="Satellite preview"/>
              <button className="remove" onClick={()=>{setFile(null);setPreview(null);setResult(null)}}><X/></button>
            </div>}

            <button className="primary" disabled={!file || loading} onClick={extract}>
              {loading ? <><Loader2 className="spin"/> Extracting roads...</> : <><Map size={19}/> Extract Road Network</>}
            </button>
          </div>

          <div className="panel resultPanel">
            <div className="panelHead"><h3>2. Road Extraction Result</h3><span>WHITE = ROAD</span></div>
            <div className="resultBox">
              {maskUrl ? <img src={maskUrl} alt="Road mask"/> :
                <div className="empty"><ImageIcon size={44}/><strong>Your road mask will appear here</strong><span>Upload an image and click Extract Road Network</span></div>}
            </div>
            <div className="actions">
              <a className={!result ? "disabled action" : "action"} href={result ? `${API}/api/results/${result.id}/download` : "#"} download><Download size={18}/> Download</a>
              <button className="action" disabled={!result} onClick={share}><Share2 size={18}/> Share</button>
              {result && <a className="action" href={`${API}${result.original_url}`} target="_blank" rel="noreferrer"><ImageIcon size={18}/> Original</a>}
            </div>
            {result?.analysis && <div className="analysisPanel">
              <div className="analysisHeading"><h4>Road Network Analysis</h4><a className="action reportAction" href={`${API}/api/results/${result.id}/report.csv`}><FileSpreadsheet size={17}/> Download Report</a></div>
              <div className="metricGrid">
                <div className="metric"><span>Road coverage</span><strong>{result.analysis.road_density_percent}%</strong></div>
                <div className="metric"><span>Average road width</span><strong>{result.analysis.average_road_width_pixels} px</strong></div>
                <div className="metric"><span>Estimated intersections</span><strong>{result.analysis.intersection_estimate}</strong></div>
                <div className="metric"><span>Connected regions</span><strong>{result.analysis.connected_road_regions}</strong></div>
              </div>
              <p className="analysisNote">{result.analysis.measurement_note} {result.analysis.classification_note}</p>
              <div className="classLine"><span>Narrow: {result.analysis.width_class_pixels.narrow}</span><span>Medium: {result.analysis.width_class_pixels.medium}</span><span>Wide: {result.analysis.width_class_pixels.wide}</span></div>
              <button className="action" onClick={loadAdvanced} disabled={advancedLoading}>{advancedLoading ? "Analysing..." : "Analyse network + density grid"}</button>
              {network && <div className="advancedStats">
                <h4>Road Network Graph</h4>
                <div className="classLine"><span>Nodes: {network.node_count}</span><span>Edges: {network.edge_count}</span><span>Intersections: {network.intersection_count}</span><span>Dead ends: {network.dead_end_count}</span><span>Disconnected regions: {network.disconnected_road_regions}</span></div>
                <p className="analysisNote">{network.note}</p>
                <h4>Regional Road Density (5 × 5)</h4>
                <div className="densityGrid">{densityGrid?.cells?.map(cell => <div key={`${cell.row}-${cell.column}`} title={`Row ${cell.row+1}, Column ${cell.column+1}: ${cell.road_density_percent}%`} style={{opacity:0.25 + cell.road_density_percent/100, borderColor:cell.low_density ? "#e2a64b" : "#3caa78"}}>{cell.road_density_percent}%</div>)}</div>
                <p className="analysisNote">Low-density cells: {densityGrid?.lowest_density_cells?.map(c=>`(${c.row+1},${c.column+1})`).join(", ")}</p>
                {network.nodes?.length > 1 && <div className="routeControls"><h4>Shortest path between graph nodes</h4><select value={startNode} onChange={e=>setStartNode(e.target.value)}>{network.nodes.map(n=><option key={n.id} value={n.id}>Node {n.id} · {n.type} ({n.x}, {n.y})</option>)}</select><select value={endNode} onChange={e=>setEndNode(e.target.value)}>{network.nodes.map(n=><option key={n.id} value={n.id}>Node {n.id} · {n.type} ({n.x}, {n.y})</option>)}</select><button className="action" onClick={findRoute}>Calculate shortest path</button>{routeResult && <p className="analysisNote">Route length: {routeResult.length_pixels} pixels · Nodes: {routeResult.node_path.join(" → ")}</p>}</div>}
                <a className="action" href={`${API}/api/results/${result.id}/network`} target="_blank" rel="noreferrer">View graph data (JSON)</a>
                <a className="action" href={`${API}/api/results/${result.id}/geojson`} target="_blank" rel="noreferrer">GeoJSON (requires georeferencing)</a>
              </div>}
            </div>}
          </div>
        </section>

        <section className="historySection changeSection">
          <div className="sectionTitle"><div><p className="eyebrow">TEMPORAL ANALYSIS</p><h3>Road Change Detection</h3></div><span>Compare two dates</span></div>
          <div className="compareInputs">
            <label>Earlier satellite image<input type="file" accept="image/*" onChange={e=>{setEarlier(e.target.files[0] || null);setComparison(null)}}/></label>
            <label>Later satellite image<input type="file" accept="image/*" onChange={e=>{setLater(e.target.files[0] || null);setComparison(null)}}/></label>
          </div>
          <button className="primary" disabled={!earlier || !later || advancedLoading} onClick={compareDates}>{advancedLoading ? "Comparing..." : "Compare Road Networks"}</button>
          {comparison && <div className="analysisPanel"><h4>Road change comparison · {comparison.change_percent}% changed pixels</h4>
            <div className="classLine"><span>New: {comparison.new_road_pixels} px</span><span>Removed: {comparison.removed_road_pixels} px</span><span>Unchanged: {comparison.unchanged_road_pixels} px</span></div>
            <img className="comparisonImage" src={`data:image/png;base64,${comparison.image}`} alt="Road change overlay"/>
            <p className="analysisNote">Green = newly detected; red = no longer detected; blue = unchanged. {comparison.warning}</p>
          </div>}
        </section>

        <section className="historySection">
          <div className="sectionTitle"><div><p className="eyebrow">LIBRARY</p><h3>Previously Obtained Images</h3></div><button onClick={loadHistory}><History size={17}/> Refresh</button></div>
          <div className="historyGrid">
            {history.length === 0 && <div className="emptyHistory">No processed images yet.</div>}
            {history.map(item => (
              <button className="historyCard" key={item.id} onClick={()=>openHistory(item)}>
                <img src={`${API}/api/results/${item.id}/mask`} alt="Road result"/>
                <div><strong>{item.original_name}</strong><span>{new Date(item.created_at).toLocaleString()}</span></div>
              </button>
            ))}
          </div>
        </section>
      </main>
      <footer>RoadVision AI • CNN + U-Net Satellite Road Extraction</footer>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
