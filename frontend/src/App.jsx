import React, { useState } from 'react';
import { Search, Loader2 } from 'lucide-react';

const API_URL = 'http://localhost:8000';

function App() {
  const [query, setQuery] = useState('');
  const [denseOnly, setDenseOnly] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/v1/ask`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ query, dense_only: denseOnly }),
      });

      if (!response.ok) {
        throw new Error('Failed to fetch from API');
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || 'An error occurred while fetching the answer.');
    } finally {
      setLoading(false);
    }
  };

  const renderAnswerWithCitations = (answer, citations) => {
    if (!answer) return null;
    if (!citations || citations.length === 0) return <span>{answer}</span>;

    // A simple regex approach to render citations like [1] or [1,2] as links
    const citationRegex = /\[([\d,\s]+)\]/g;
    const parts = [];
    let lastIndex = 0;
    let match;

    while ((match = citationRegex.exec(answer)) !== null) {
      // Push text before the match
      if (match.index > lastIndex) {
        parts.push(answer.substring(lastIndex, match.index));
      }

      const ids = match[1].split(',').map(id => id.trim());
      const elements = ids.map((id, idx) => (
        <React.Fragment key={`${match.index}-${id}`}>
          <a href={`#chunk-${id}`} className="citation-link" title="Jump to source chunk">[{id}]</a>
          {idx < ids.length - 1 && ', '}
        </React.Fragment>
      ));

      parts.push(<span key={match.index}>{elements}</span>);
      lastIndex = citationRegex.lastIndex;
    }

    if (lastIndex < answer.length) {
      parts.push(answer.substring(lastIndex));
    }

    return parts;
  };

  return (
    <div className="app-container">
      <header>
        <h1>Hybrid RAG</h1>
        <p style={{ color: 'var(--text-secondary)' }}>
          Production-grade Retrieval-Augmented Generation
        </p>
      </header>

      <main className="glass-panel">
        <form onSubmit={handleSearch} className="search-form">
          <input
            type="text"
            className="search-input"
            placeholder="Ask a question..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={loading}
          />
          <button type="submit" className="search-button" disabled={loading || !query.trim()}>
            {loading ? <Loader2 size={20} className="animate-spin" style={{ animation: 'spin 1s linear infinite' }} /> : <Search size={20} />}
          </button>
        </form>

        <div className="controls">
          <span>Retrieval Mode: </span>
          <label className="toggle-switch">
            <input
              type="checkbox"
              checked={denseOnly}
              onChange={(e) => setDenseOnly(e.target.checked)}
              disabled={loading}
            />
            <span className="slider"></span>
          </label>
          <span>{denseOnly ? 'Dense Only (ChromaDB)' : 'Hybrid (ChromaDB + BM25)'}</span>
        </div>
      </main>

      {error && (
        <div className="glass-panel" style={{ borderLeft: '4px solid #ef4444' }}>
          <p style={{ color: '#ef4444' }}>{error}</p>
        </div>
      )}

      {result && (
        <div className="results-container animate-fade-in">
          {/* Main Answer Area */}
          <div className="main-result">
            <div className="glass-panel answer-box">
              <h3>Generated Answer</h3>
              <div className="answer-text">
                {result.is_idk ? (
                  <span style={{ color: 'var(--text-secondary)' }}>
                    I don't have enough context to answer this question.
                  </span>
                ) : (
                  renderAnswerWithCitations(result.answer, result.verified_citations)
                )}
              </div>
            </div>

            {/* Citations Details */}
            {result.verified_citations && result.verified_citations.length > 0 && (
              <div className="glass-panel answer-box">
                <h3>Citation Verification</h3>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                  {result.verified_citations.map((cit, idx) => (
                    <div key={idx} style={{ fontSize: '0.9rem' }}>
                      <strong style={{ color: cit.is_supported ? 'var(--success-color)' : '#ef4444' }}>
                        [{cit.chunk_number}] {cit.is_supported ? 'Supported' : 'Unsupported'}:
                      </strong>{' '}
                      {cit.reasoning}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Sidebar */}
          <div className="sidebar">
            {/* Confidence Scores */}
            {result.confidence && (
              <div className="glass-panel scores-box">
                <h3>Confidence Scores</h3>
                <div className="score-row">
                  <span className="score-label">Overall Match</span>
                  <span className="score-value">{(result.confidence.overall_score * 100).toFixed(0)}%</span>
                </div>
                <div className="score-row">
                  <span className="score-label">Retrieval Relevance</span>
                  <span className="score-value">{(result.confidence.retrieval_relevance * 100).toFixed(0)}%</span>
                </div>
                <div className="score-row">
                  <span className="score-label">Citation Support</span>
                  <span className="score-value">{(result.confidence.citation_support * 100).toFixed(0)}%</span>
                </div>
                <div className="score-row">
                  <span className="score-label">Completeness</span>
                  <span className="score-value">{(result.confidence.completeness * 100).toFixed(0)}%</span>
                </div>
              </div>
            )}

            {/* Retrieved Chunks */}
            <div className="glass-panel chunks-box">
              <h3>Retrieved Context ({result.chunks_used?.length || 0})</h3>
              {result.chunks_used?.map((chunk, idx) => (
                <div key={idx} className="chunk-card" id={`chunk-${idx + 1}`}>
                  <div className="chunk-meta">
                    <span>Source: {chunk.metadata?.source_file?.split('/').pop() || 'Unknown'}</span>
                    <span>RRF: {chunk.rrf_score?.toFixed(3)}</span>
                  </div>
                  <div className="chunk-text" title={chunk.text}>
                    <span style={{color: 'white', marginRight: '5px'}}>[{idx + 1}]</span>
                    {chunk.text}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
