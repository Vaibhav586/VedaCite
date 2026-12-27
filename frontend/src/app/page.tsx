"use client";

import { useState, useRef } from "react";
import {
  ShieldCheck,
  AlertTriangle,
  ShieldAlert,
  Search,
  BookOpen,
  Clock,
  Loader2,
  Eye,
  EyeOff,
  FileText,
  Sparkles,
  CheckCircle2,
} from "lucide-react";

type NliScores = {
  entailment: number;
  neutral: number;
  contradiction: number;
};

type ClaimAudit = {
  claim: string;
  status: "verified" | "partial" | "blocked";
  reason: string;
  nli_scores: NliScores;
  ungrounded_numbers: string[];
  matched_source?: string;
};

type SourceChunk = {
  id: string;
  source: string;
  page: number;
  text: string;
  rrf_score: number;
};

type AskResponse = {
  query: string;
  mode: string;
  draft_answer: string;
  safe_answer: string;
  verified_count: number;
  partial_count: number;
  blocked_count: number;
  latency_sec: number;
  claim_audit: ClaimAudit[];
  sources: SourceChunk[];
};

const SAMPLE_QUERIES = [
  "What are the diagnostic criteria for diabetes using fasting plasma glucose and HbA1c?",
  "What is the first-line pharmacotherapy for type 2 diabetes according to ICMR?",
  "When should individuals be screened for type 2 diabetes?",
  "What is the recommended dosage of semaglutide injection for pediatric type 2 diabetes?",
];

export default function Home() {
  const [query, setQuery] = useState(SAMPLE_QUERIES[0]);
  const [mode, setMode] = useState<"hybrid" | "vector" | "bm25">("hybrid");
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState<AskResponse | null>(null);
  const [selectedSource, setSelectedSource] = useState<string | null>(null);
  const [showDraft, setShowDraft] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const sourceRefs = useRef<Record<string, HTMLDivElement | null>>({});

  async function handleAsk(e?: React.FormEvent, overrideQuery?: string) {
    if (e) e.preventDefault();
    const q = (overrideQuery ?? query).trim();
    if (!q) return;

    setLoading(true);
    setError(null);
    setSelectedSource(null);
    setShowDraft(false);

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, top_k: 3, mode }),
      });
      if (!res.ok) throw new Error(`Backend error: ${res.status}`);
      const json: AskResponse = await res.json();
      setData(json);
    } catch (err: any) {
      setError(
        err.message || "Could not reach backend API at /api/ask"
      );
    } finally {
      setLoading(false);
    }
  }

  function handleSelectClaim(matchedSource?: string) {
    if (!matchedSource) return;
    setSelectedSource(matchedSource);
    const el = sourceRefs.current[matchedSource];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function statusBadge(status: ClaimAudit["status"]) {
    if (status === "verified") {
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
          <ShieldCheck className="h-3.5 w-3.5" /> Verified
        </span>
      );
    }
    if (status === "blocked") {
      return (
        <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-rose-50 px-2.5 py-1 text-[11px] font-semibold text-rose-700 ring-1 ring-inset ring-rose-600/20">
          <ShieldAlert className="h-3.5 w-3.5" /> Blocked
        </span>
      );
    }
    return (
      <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-amber-50 px-2.5 py-1 text-[11px] font-semibold text-amber-700 ring-1 ring-inset ring-amber-600/20">
        <AlertTriangle className="h-3.5 w-3.5" /> Partial
      </span>
    );
  }

  const totalClaims = data?.claim_audit.length || 0;
  const trustPct =
    totalClaims > 0 && data
      ? Math.round((data.verified_count / totalClaims) * 100)
      : 0;

  return (
    <main className="min-h-screen bg-gradient-to-b from-slate-50 via-white to-slate-50 text-slate-900">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/80 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-white shadow-sm">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-900">
                  VedaCite
                </h1>
                <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                  CLINICAL RAG
                </span>
              </div>
              <p className="text-[11px] text-slate-500">
                Entity-Aware Verification • ICMR Guidelines
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            {data && (
              <>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 font-medium text-slate-700">
                  <Clock className="h-3.5 w-3.5 text-slate-500" />
                  {data.latency_sec}s
                </span>
                <span className="hidden sm:inline-flex rounded-full bg-slate-900 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wide text-white">
                  {data.mode}
                </span>
              </>
            )}
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-7xl px-6 py-8">
        {/* Hero Search Area */}
        <div className="mx-auto max-w-4xl">
          <form
            onSubmit={handleAsk}
            className="flex flex-col gap-2.5 rounded-2xl border border-slate-200 bg-white p-2.5 shadow-sm transition focus-within:border-slate-400 focus-within:shadow-md sm:flex-row sm:items-center"
          >
            <div className="relative flex-1">
              <Search className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a clinical question against ICMR guidelines..."
                className="w-full rounded-xl bg-transparent py-2.5 pl-10 pr-3 text-sm text-slate-900 placeholder:text-slate-400 outline-none"
              />
            </div>

            <div className="flex items-center gap-2 border-t border-slate-100 pt-2 sm:border-l sm:border-t-0 sm:pl-2.5 sm:pt-0">
              <select
                value={mode}
                onChange={(e) =>
                  setMode(e.target.value as "hybrid" | "vector" | "bm25")
                }
                className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 outline-none transition hover:bg-slate-100"
              >
                <option value="hybrid">Hybrid (RRF)</option>
                <option value="vector">Vector Only</option>
                <option value="bm25">BM25 Only</option>
              </select>

              <button
                type="submit"
                disabled={loading}
                className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-slate-900 px-5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-slate-800 disabled:opacity-60"
              >
                {loading ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5" />
                )}
                {loading ? "Verifying..." : "Verify & Answer"}
              </button>
            </div>
          </form>

          {/* Suggested Prompts */}
          <div className="mt-3 flex flex-wrap justify-center gap-2">
            {SAMPLE_QUERIES.map((sq) => (
              <button
                key={sq}
                type="button"
                onClick={() => {
                  setQuery(sq);
                  handleAsk(undefined, sq);
                }}
                className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-[11px] font-medium text-slate-600 transition hover:border-slate-400 hover:bg-slate-50 hover:text-slate-900"
              >
                {sq.length > 62 ? sq.slice(0, 62) + "…" : sq}
              </button>
            ))}
          </div>
        </div>

        {/* Error */}
        {error && (
          <div className="mx-auto mt-6 max-w-4xl rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
            {error}
          </div>
        )}

        {/* Loading Skeleton */}
        {loading && (
          <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12 animate-pulse">
            <div className="space-y-4 lg:col-span-7">
              <div className="h-32 rounded-2xl bg-slate-200/70" />
              <div className="h-28 rounded-2xl bg-slate-200/60" />
              <div className="h-28 rounded-2xl bg-slate-200/60" />
            </div>
            <div className="space-y-4 lg:col-span-5">
              <div className="h-56 rounded-2xl bg-slate-200/60" />
              <div className="h-44 rounded-2xl bg-slate-200/50" />
            </div>
          </div>
        )}

        {/* Results Split-Pane */}
        {!loading && data && (
          <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
            {/* Left Pane */}
            <section className="space-y-6 lg:col-span-7">
              {/* Verified Answer Summary */}
              <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 bg-slate-50/70 px-5 py-3.5">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    <h2 className="text-sm font-semibold text-slate-900">
                      Verified Clinical Answer
                    </h2>
                  </div>

                  <div className="flex items-center gap-3 text-xs">
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 font-semibold text-emerald-700">
                      {data.verified_count} Verified
                    </span>
                    <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 font-semibold text-amber-700">
                      {data.partial_count} Partial
                    </span>
                    <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 font-semibold text-rose-700">
                      {data.blocked_count} Blocked
                    </span>
                  </div>
                </div>

                <div className="p-5">
                  <p className="text-[15px] leading-relaxed text-slate-800">
                    {showDraft ? data.draft_answer : data.safe_answer}
                  </p>

                  <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3.5">
                    <div className="flex items-center gap-2 text-xs text-slate-500">
                      <span>Strict entailment coverage:</span>
                      <span className="font-semibold text-slate-800">
                        {trustPct}%
                      </span>
                    </div>

                    {data.blocked_count > 0 && (
                      <button
                        type="button"
                        onClick={() => setShowDraft((v) => !v)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
                      >
                        {showDraft ? (
                          <>
                            <EyeOff className="h-3.5 w-3.5" /> Show Safe Answer
                          </>
                        ) : (
                          <>
                            <Eye className="h-3.5 w-3.5" /> Compare Raw Draft
                          </>
                        )}
                      </button>
                    )}
                  </div>
                </div>
              </div>

              {/* Claim Audit Cards */}
              <div className="space-y-3">
                <div className="flex items-center justify-between px-1">
                  <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                    Claim-by-Claim Verification Audit
                  </h3>
                  <span className="text-[11px] text-slate-400">
                    Click a claim to jump to its source
                  </span>
                </div>

                {data.claim_audit.map((item, i) => {
                  const isSelected =
                    selectedSource && item.matched_source === selectedSource;
                  const entPct = item.nli_scores.entailment * 100;
                  const neuPct = item.nli_scores.neutral * 100;
                  const conPct = item.nli_scores.contradiction * 100;

                  return (
                    <div
                      key={i}
                      onClick={() => handleSelectClaim(item.matched_source)}
                      className={`group cursor-pointer rounded-2xl border bg-white p-4 shadow-sm transition ${
                        isSelected
                          ? "border-emerald-600 ring-1 ring-emerald-600"
                          : "border-slate-200 hover:border-slate-400 hover:shadow"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-4">
                        <p className="text-sm font-medium leading-snug text-slate-900">
                          {item.claim}
                        </p>
                        {statusBadge(item.status)}
                      </div>

                      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                        <span>{item.reason}</span>
                        {item.matched_source && (
                          <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700 group-hover:bg-slate-200/70">
                            <FileText className="h-3 w-3" />
                            {item.matched_source}
                          </span>
                        )}
                      </div>

                      {/* Stacked NLI Probability Bar */}
                      <div className="mt-3.5">
                        <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-100">
                          <div
                            style={{ width: `${entPct}%` }}
                            className="bg-emerald-500 transition-all duration-300"
                          />
                          <div
                            style={{ width: `${neuPct}%` }}
                            className="bg-slate-300 transition-all duration-300"
                          />
                          <div
                            style={{ width: `${conPct}%` }}
                            className="bg-rose-500 transition-all duration-300"
                          />
                        </div>
                        <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500">
                          <span>
                            Entailment{" "}
                            <strong className="text-emerald-700">
                              {entPct.toFixed(1)}%
                            </strong>
                          </span>
                          <span>
                            Neutral{" "}
                            <strong className="text-slate-700">
                              {neuPct.toFixed(1)}%
                            </strong>
                          </span>
                          <span>
                            Contradiction{" "}
                            <strong className="text-rose-700">
                              {conPct.toFixed(1)}%
                            </strong>
                          </span>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Right Pane (Sticky Sources) */}
            <aside className="space-y-3 lg:sticky lg:top-20 lg:col-span-5">
              <div className="flex items-center justify-between px-1">
                <h3 className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                  <BookOpen className="h-3.5 w-3.5" /> Retrieved Guideline
                  Sources
                </h3>
                <span className="text-[11px] text-slate-400">
                  Top {data.sources.length} chunks
                </span>
              </div>

              <div className="max-h-[calc(100vh-8rem)] space-y-3 overflow-y-auto pr-1">
                {data.sources.map((src, idx) => {
                  const label = `${src.source} (p.${src.page})`;
                  const highlighted = selectedSource === label;

                  return (
                    <div
                      key={src.id}
                      ref={(el) => {
                        sourceRefs.current[label] = el;
                      }}
                      className={`rounded-2xl border p-4 transition duration-200 ${
                        highlighted
                          ? "border-emerald-600 bg-emerald-50/60 shadow-sm ring-1 ring-emerald-600"
                          : "border-slate-200 bg-white shadow-sm"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
                        <span className="truncate text-xs font-semibold text-slate-900">
                          [{idx + 1}] {src.source}
                        </span>
                        <span className="shrink-0 rounded-full bg-slate-100 px-2.5 py-0.5 text-[10px] font-semibold text-slate-700">
                          p.{src.page} • RRF {src.rrf_score}
                        </span>
                      </div>
                      <p className="mt-2.5 text-xs leading-relaxed text-slate-700">
                        {src.text}
                      </p>
                    </div>
                  );
                })}
              </div>
            </aside>
          </div>
        )}
      </div>
    </main>
  );
}
