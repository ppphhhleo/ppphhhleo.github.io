export default function Pin() {
    const proj = <a href="https://ieeevis.org/year/2025/program/papers.html?filter=titles&search=FlowForge:+Guiding+the+Creation+of+Multi-agent+Workflows+with+Interactive+Visualizations+as+a+Thinking+Scaffold" 
    target="_blank" rel="noopener noreferrer" className="font-semibold hover:text-blue-500"> FlowForge</a>;
    return (
      <div className="px-3 py-2 mt-5 rounded-lg shadow-sm" style={{ borderWidth: 1, borderColor: 'var(--pin-border)' }}>
        <p style={{ color: 'var(--pin-text)' }}>
           Vienna, Nov 3–7 — presenting 
           {proj}.  {"Come say hi :) "}
          Lowkey hunting for 2026 Summer internships.
        </p>
      </div>
    );
  }
  