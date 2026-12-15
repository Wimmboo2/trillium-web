import React, { useState } from "react";
import { CheckCircle2, Cpu, Globe, RefreshCw, X, type LucideIcon } from "lucide-react";
import { DEFAULT_ONNX_URL } from "../engine/adapter";
import type { BackendConfig, BackendKind, EngineHealth } from "../types/chess";

interface ComputeDrawerProps {
  open: boolean;
  config: BackendConfig;
  health: EngineHealth | null;
  onnxProgress: number | null;
  onClose: () => void;
  onSaveConfig: (cfg: BackendConfig) => void;
  onTestHealth: (cfg: BackendConfig) => Promise<EngineHealth>;
}

const COLAB_REFERENCE_URL =
  "https://colab.research.google.com/drive/1pJND-kD9SjfahHd0urpnCK-QlUBehmrU?usp=sharing";

const BACKENDS: {
  kind: BackendKind;
  title: string;
  desc: string;
  Icon: LucideIcon;
}[] = [
  {
    kind: "colab",
    title: "Colab T4 GPU Tunnel",
    desc: "Point engine compute to a Google Colab T4 quick tunnel for 3157-Elo MCTS.",
    Icon: Cpu,
  },
  {
    kind: "modal",
    title: "Modal Serverless GPU",
    desc: "Auto-scaling T4/L4 GPU endpoint with zero idle cost.",
    Icon: Cpu,
  },
  {
    kind: "webgpu",
    title: "Browser WebGPU / ONNX",
    desc: "Run quantized Trillium-75M locally in your browser via WebGPU or WASM.",
    Icon: Globe,
  },
];

export const ComputeDrawer: React.FC<ComputeDrawerProps> = ({
  open,
  config,
  health,
  onnxProgress,
  onClose,
  onSaveConfig,
  onTestHealth,
}) => {
  const [draft, setDraft] = useState<BackendConfig>(config);
  const [testing, setTesting] = useState(false);
  const [testError, setTestError] = useState<string | null>(null);
  const [lastPing, setLastPing] = useState<EngineHealth | null>(health);

  if (!open) return null;

  const handleSelectKind = (kind: BackendKind) => {
    const next = { ...draft, kind };
    setDraft(next);
    setTestError(null);
    setLastPing(null);
    onSaveConfig(next);
  };

  const handleTest = async () => {
    setTesting(true);
    setTestError(null);
    onSaveConfig(draft);
    try {
      const res = await onTestHealth(draft);
      setLastPing(res);
    } catch (err) {
      setTestError(err instanceof Error ? err.message : "Connection failed");
      setLastPing(null);
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="drawer-panel"
        onClick={(e) => e.stopPropagation()}
        aria-label="Compute Backend Settings"
      >
        <div className="panel-header">
          <div className="panel-title-row">
            <Cpu size={18} strokeWidth={1.75} />
            <h2 className="panel-title">Compute Backend</h2>
          </div>
          <button type="button" className="btn-icon" onClick={onClose} aria-label="Close">
            <X size={16} strokeWidth={1.75} />
          </button>
        </div>

        <div className="panel-body">
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
            Bot moves and Game Review route through your selected compute backend.
          </div>

          <div className="lobby-cards">
            {BACKENDS.map(({ kind, title, desc, Icon }) => {
              const active = draft.kind === kind;
              return (
                <button
                  key={kind}
                  type="button"
                  className="lobby-card"
                  style={{
                    borderColor: active ? "var(--accent)" : "var(--border-subtle)",
                    backgroundColor: active ? "var(--bg-card-hover)" : "var(--bg-card)",
                  }}
                  onClick={() => handleSelectKind(kind)}
                >
                  <div className="lobby-card-icon">
                    <Icon size={18} strokeWidth={1.75} />
                  </div>
                  <div>
                    <div className="lobby-card-title">{title}</div>
                    <div className="lobby-card-desc">{desc}</div>
                  </div>
                </button>
              );
            })}
          </div>

          {(draft.kind === "colab" || draft.kind === "modal") && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div>
                <div className="field-label">
                  <span>{draft.kind === "colab" ? "Colab Tunnel URL" : "Modal Endpoint URL"}</span>
                </div>
                <input
                  type="url"
                  className="text-input mono"
                  placeholder={
                    draft.kind === "colab"
                      ? "https://example.trycloudflare.com"
                      : "https://wimmboo2--trillium-75m-gpu-fastapi-app.modal.run"
                  }
                  value={draft.kind === "colab" ? draft.colabUrl : draft.modalUrl}
                  onChange={(e) => {
                    const next =
                      draft.kind === "colab"
                        ? { ...draft, colabUrl: e.target.value }
                        : { ...draft, modalUrl: e.target.value };
                    setDraft(next);
                    onSaveConfig(next);
                  }}
                />
                {draft.kind === "colab" && (
                  <div
                    style={{
                      marginTop: 6,
                      fontSize: 11.5,
                      color: "var(--text-secondary)",
                      lineHeight: 1.45,
                      overflowWrap: "anywhere",
                    }}
                  >
                    <span>Reference: </span>
                    <a
                      href={COLAB_REFERENCE_URL}
                      target="_blank"
                      rel="noopener noreferrer"
                      style={{
                        color: "var(--accent)",
                        textDecoration: "underline",
                        fontFamily: "var(--font-mono)",
                      }}
                    >
                      {COLAB_REFERENCE_URL}
                    </a>
                  </div>
                )}
              </div>
              <div>
                <div className="field-label">
                  <span>Bearer API Key (optional)</span>
                </div>
                <input
                  type="password"
                  className="text-input mono"
                  placeholder="Paste session token from Colab / Modal"
                  value={draft.kind === "colab" ? draft.colabApiKey : draft.modalApiKey}
                  onChange={(e) => {
                    const next =
                      draft.kind === "colab"
                        ? { ...draft, colabApiKey: e.target.value }
                        : { ...draft, modalApiKey: e.target.value };
                    setDraft(next);
                    onSaveConfig(next);
                  }}
                />
              </div>
            </div>
          )}

          {draft.kind === "webgpu" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="field-label">
                <span>ONNX Model URL (cached in IndexedDB)</span>
              </div>
              <input
                type="url"
                className="text-input mono"
                placeholder={DEFAULT_ONNX_URL}
                value={draft.onnxUrl}
                onChange={(e) => {
                  const next = { ...draft, onnxUrl: e.target.value };
                  setDraft(next);
                  onSaveConfig(next);
                }}
              />
              {onnxProgress !== null && onnxProgress < 100 && (
                <div>
                  <div className="field-label tabular-nums">
                    <span>Downloading ONNX weights</span>
                    <span>{onnxProgress}%</span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${onnxProgress}%` }} />
                  </div>
                </div>
              )}
            </div>
          )}

          <button type="button" className="btn-secondary" onClick={handleTest} disabled={testing}>
            <RefreshCw size={14} strokeWidth={1.75} />
            {testing ? "Testing Connection..." : "Test Connection"}
          </button>

          {testError && <div className="inline-error">{testError}</div>}

          {lastPing && !testError && (
            <div className="inline-banner" style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 700 }}>
                <CheckCircle2 size={15} color="#81b64c" strokeWidth={2} />
                <span>{lastPing.status === "ready" ? "Engine Ready" : "Loading Weights"}</span>
                {lastPing.latencyMs !== undefined && (
                  <span className="mono tabular-nums" style={{ marginLeft: "auto", color: "var(--text-secondary)" }}>
                    {lastPing.latencyMs} ms
                  </span>
                )}
              </div>
              <div className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                Device: {lastPing.device} &middot; {lastPing.precision}
              </div>
              <div className="mono tabular-nums" style={{ fontSize: 12, color: "var(--text-muted)" }}>
                Checkpoint step {lastPing.model_step.toLocaleString()}
              </div>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
};
