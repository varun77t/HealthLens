import { useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { PageHead } from "../components/Chrome";
import { FactorList, ResultCard } from "../components/ResultParts";
import { SaveButton, SaveForm } from "../components/SaveAnalysis";
import { toPayload } from "../lib/intake";
import { useSession } from "../state";
import type { Disease, FeatureSpec, SourceKind } from "../types";

const CHECKS: Record<string, { eyebrow: string; subject: string }> = {
  heart: { eyebrow: "Heart check", subject: "Your heart health" },
  kidney: { eyebrow: "Kidney check", subject: "Your kidney health" },
  diabetes: { eyebrow: "Blood sugar check", subject: "Your blood sugar" },
};

/** "a", "a and b", "a, b and c". */
function listOf(items: string[]): string {
  if (items.length < 2) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/**
 * The result.
 *
 * The **category** is the headline rather than the percentage. The category's upper
 * boundary is the model's own operating threshold, so it cannot contradict the model's
 * decision, whereas a percentage read against an assumed 50% can.
 *
 * What moved the estimate is said in plain sentences with a direction, and nothing on this
 * page talks about how the estimate is made.
 */
export default function Result() {
  const { disease } = useParams<{ disease: Disease }>();
  const nav = useNavigate();
  const session = useSession();
  const [downloading, setDownloading] = useState(false);
  const [saveOpen, setSaveOpen] = useState(false);
  const [savedId, setSavedId] = useState<string | null>(null);

  const p = session.prediction;
  const schema = session.schema;

  if (!p || !schema || !session.confirmed) {
    nav(`/app/${disease ?? ""}`, { replace: true });
    return null;
  }

  const featureOf = (name: string): FeatureSpec | undefined =>
    schema.features.find((f) => f.name === name);

  const sourceKind: SourceKind = session.extraction
    ? "upload"
    : session.sampleId
      ? "sample"
      : "manual";

  const download = async () => {
    setDownloading(true);
    try {
      const blob = await api.reportPdf(disease!, {
        ...p,
        ...(session.sourceDocument ? { source_document: session.sourceDocument } : {}),
      } as never);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${disease}-analysis.pdf`;
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div>
      <PageHead
        eyebrow={CHECKS[disease!]?.eyebrow}
        title={
          <>
            {CHECKS[disease!]?.subject ?? p.module}, <em>explained.</em>
          </>
        }
        display
        back={{ to: `/app/${disease}/review`, label: "Change an answer" }}
      />

      <ResultCard
        bandLabel={p.risk_band.label}
        probability={p.probability}
        sourceDocument={session.sourceDocument}
      />

      {/* --- factors, in plain language ------------------------------------------- */}
      {p.explanation && (
        <section className="mt-12">
          <h2 className="display text-[1.9rem] sm:text-[2.4rem]">
            Here's what stood out.
          </h2>
          <p className="mt-2 max-w-prose text-sm text-muted">
            The details that moved your estimate the most.
          </p>
          <FactorList contributions={p.explanation.contributions} featureOf={featureOf} />
        </section>
      )}

      {/* --- what was missing ------------------------------------------------------ */}
      {(p.imputed_features.length > 0 || p.extrapolated_features.length > 0) && (
        <section className="mt-12">
          {p.imputed_features.length > 0 && (
            <>
              <h2 className="display text-[1.9rem] sm:text-[2.4rem]">
                Add missing results.
              </h2>
              <p className="mt-2 max-w-prose text-sm text-body">
                You gave {p.n_features_provided} of {p.n_features_expected} details. Adding
                your{" "}
                {listOf(p.imputed_features.map((n) => (featureOf(n)?.label ?? n).toLowerCase()))}{" "}
                would give a clearer estimate.
              </p>
              <button
                className="btn-secondary mt-4"
                onClick={() =>
                  nav(`/app/${disease}/review`, { state: { edit: p.imputed_features[0] } })
                }
              >
                Add these values
              </button>
            </>
          )}
          {p.extrapolated_features.length > 0 && (
            <p className="mt-4 max-w-prose text-sm text-caution">
              These values look unusual, so please double-check them:{" "}
              {listOf(p.extrapolated_features.map((e) => featureOf(e.feature)?.label ?? e.feature))}
              .
            </p>
          )}
        </section>
      )}

      {/* --- actions: one row; the save form opens full width below it ------------ */}
      <div className="mt-12 border-t border-line pt-8">
        <div className="flex flex-wrap items-center gap-3">
          <button className="btn-primary" onClick={download} disabled={downloading}>
            <DownloadIcon />
            {downloading ? "Preparing…" : "Download report"}
          </button>
          <SaveButton open={saveOpen} savedId={savedId} onOpen={() => setSaveOpen(true)} />
          <button className="btn-secondary" onClick={() => nav(`/app/${disease}/review`)}>
            Change an answer
          </button>
          <button
            className="btn-quiet"
            onClick={() => {
              session.reset();
              nav("/app");
            }}
          >
            Start over
          </button>
        </div>

        {saveOpen && !savedId && (
          <SaveForm
            disease={disease!}
            features={toPayload(session.values)}
            sourceKind={sourceKind}
            sourceDocument={session.sourceDocument}
            onSaved={(id) => {
              setSavedId(id);
              setSaveOpen(false);
            }}
            onCancel={() => setSaveOpen(false)}
          />
        )}
      </div>
    </div>
  );
}

function DownloadIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14" />
    </svg>
  );
}
