import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, ApiError } from "../api";
import { ErrorBox, Note, PageHead, Spinner } from "../components/Chrome";
import { UploadDropzone } from "../components/UploadDropzone";
import { emptyIntake, fromExtraction } from "../lib/intake";
import { useSession } from "../state";
import type { Disease, DemoReportsResponse, SchemaResponse } from "../types";

const HEADINGS: Record<string, string> = {
  heart: "Heart check",
  kidney: "Kidney check",
  diabetes: "Blood sugar check",
};

/**
 * The assessment entry screen: upload first, manual entry as the fallback.
 *
 * The promise made here is deliberately modest — "the information available in your
 * report", not "your report". Real documents do not contain every field a model uses, and
 * a screen that implies otherwise sets up the review step to look like a failure rather
 * than the point.
 */
export default function Start() {
  const { disease } = useParams<{ disease: Disease }>();
  const nav = useNavigate();
  const session = useSession();

  const [schema, setSchema] = useState<SchemaResponse | null>(null);
  const [demos, setDemos] = useState<DemoReportsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!disease) return;
    setError(null);
    Promise.all([api.schema(disease), api.demoReports(disease).catch(() => null)])
      .then(([s, d]) => {
        setSchema(s);
        setDemos(d);
      })
      .catch((e) => setError(e.message));
  }, [disease]);

  if (error) return <ErrorBox error={error} />;
  if (!schema || !disease) return <Spinner label="Getting things ready…" />;

  const upload = async (file: File) => {
    setBusy(true);
    setUploadError(null);
    try {
      const result = await api.extract(disease, file);
      session.start(disease, schema, fromExtraction(schema, result));
      session.setExtraction(result, file.name);
      nav(`/app/${disease}/review`);
    } catch (e) {
      setUploadError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const questionnaire = disease === "diabetes";

  const manual = () => {
    session.start(disease, schema, emptyIntake(schema));
    nav(`/app/${disease}/enter`);
  };

  return (
    <div>
      {questionnaire ? (
        <>
          {/* The blood sugar check is built on a health survey, not on lab values, so a
              report is rarely useful to it. The questionnaire leads; upload stays available. */}
          <PageHead
            eyebrow={HEADINGS[disease] ?? schema.module}
            title={
              <>
                A few questions <em>about you.</em>
              </>
            }
            display
            lead="This check is a short questionnaire about your health and everyday habits. No report needed."
            back={{ to: "/app", label: "Home" }}
          />
          <button className="btn-primary px-7 py-3 text-base" onClick={manual}>
            Start the questionnaire →
          </button>

          <div className="mt-14 border-t border-line pt-8">
            <h2 className="text-base font-semibold text-ink">Have a report with your BMI or blood pressure?</h2>
            <p className="mt-1 max-w-prose text-sm text-muted">
              Upload it and we'll fill in what we can. You'll answer the rest.
            </p>
            <div className="mt-5">
              <UploadDropzone onFile={upload} busy={busy} />
            </div>
            {uploadError && (
              <div className="mt-4">
                <Note tone="caution">{uploadError}</Note>
              </div>
            )}
          </div>
        </>
      ) : (
        <>
          <PageHead
            eyebrow={HEADINGS[disease] ?? schema.module}
            title={
              <>
                Let's read <em>your report.</em>
              </>
            }
            display
            lead="Upload a medical report, or a photo of it, and we'll pick out the information we can use."
            back={{ to: "/app", label: "Home" }}
          />

          <UploadDropzone onFile={upload} busy={busy} />

          {uploadError && (
            <div className="mt-4">
              <Note tone="caution">{uploadError}</Note>
            </div>
          )}

          <p className="mt-5 max-w-prose text-sm text-muted">
            You'll be able to check everything we found, and fill in anything missing, before we
            go any further. Photos may need a quick extra check.
          </p>

          <div className="mt-10 flex flex-col gap-2 border-t border-line pt-8 sm:flex-row sm:items-baseline sm:gap-3">
            <span className="text-sm text-muted">Don't have a report?</span>
            <button className="btn-link self-start" onClick={manual}>
              Enter information manually →
            </button>
          </div>
        </>
      )}

      {demos && demos.cases.some((c) => c.available) && (
        <div className="mt-12">
          <h2 className="display text-[1.9rem] sm:text-[2.3rem]">
            Want to try it first?
          </h2>
          <p className="mt-2 text-sm text-muted">
            Download an example report, then upload it above.
          </p>
          <div className="mt-5 grid gap-3 sm:flex sm:flex-wrap">
            {demos.cases
              .filter((c) => c.available)
              .map((c) => (
                <a
                  key={c.id}
                  href={api.demoReportUrl(disease, c.id)}
                  className="btn-secondary w-full py-2 text-sm sm:w-auto"
                  download={c.filename}
                >
                  <DownloadIcon />
                  Example report {c.example}
                </a>
              ))}
          </div>
        </div>
      )}
    </div>
  );
}

function DownloadIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14" />
    </svg>
  );
}
