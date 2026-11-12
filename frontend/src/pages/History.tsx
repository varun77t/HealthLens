import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { ErrorBox, Spinner } from "../components/Chrome";
import { asBand, BAND_TONE, formatRisk } from "../lib/plain";
import * as routes from "../lib/routes";
import type { AnalysisPage, AnalysisSummary, Disease } from "../types";

/**
 * Saved checks.
 *
 * Built like the dashboard rather than like a settings list: a large serif headline, then
 * full-width rows with the check's name in the serif and its level in its own colour, so a
 * saved result reads at a glance instead of as two lines of small print in a box.
 *
 * With nothing saved there are no filters (there is nothing to filter); the empty state
 * says how saving works and offers the three checks directly, so the page is a way
 * forward rather than a dead end.
 */

const PAGE = 10;

const DISEASES: Disease[] = ["heart", "kidney", "diabetes"];

const MODULE_NAMES: Record<Disease, string> = {
  heart: "Heart check",
  kidney: "Kidney check",
  diabetes: "Blood sugar check",
};

const CHECK_LINKS: Record<Disease, string> = {
  heart: "Check your heart",
  kidney: "Check your kidneys",
  diabetes: "Check your blood sugar",
};

function when(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function Arrow() {
  return (
    <span
      aria-hidden
      className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-ink text-ink
                 transition-transform duration-200 group-hover:translate-x-1 sm:h-10 sm:w-10"
    >
      →
    </span>
  );
}

/**
 * One saved check. On a phone it stacks (name and date, then level, then Remove); from
 * `sm` up it is one row.
 */
function Row({
  item,
  index,
  onDelete,
}: {
  item: AnalysisSummary;
  index: number;
  onDelete: (id: string) => void;
}) {
  const [confirming, setConfirming] = useState(false);
  const band = asBand(item.band_label);
  const tone = BAND_TONE[band];
  const name = item.label || MODULE_NAMES[item.disease];

  return (
    <li
      className="rise grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-3 border-b border-line py-6
                 sm:grid-cols-[minmax(0,1fr)_11rem_auto] sm:gap-x-6 sm:py-7"
      style={{ animationDelay: `${80 + index * 50}ms` }}
    >
      <Link to={routes.historyItem(item.id)} className="group col-span-2 flex min-w-0 items-center gap-4 sm:col-span-1">
        <span className="min-w-0 flex-1">
          <span className="display block text-[1.6rem] leading-tight text-ink group-hover:underline group-hover:decoration-line group-hover:underline-offset-4 sm:text-[2rem]">
            {name}
          </span>
          <span className="mt-1.5 block break-words text-sm text-muted">
            {item.label && item.label !== MODULE_NAMES[item.disease] && (
              <>{MODULE_NAMES[item.disease]} · </>
            )}
            {when(item.created_at)}
            {item.source_document && ` · ${item.source_document}`}
          </span>
        </span>
      </Link>

      <p className="flex items-baseline gap-2.5 sm:justify-self-start">
        <span aria-hidden className={`h-2.5 w-2.5 shrink-0 self-center rounded-full ${tone.dot}`} />
        <span className={`display text-[1.45rem] capitalize leading-none sm:text-[1.65rem] ${tone.text}`}>
          {item.band_label}
        </span>
        <span className="tnum text-sm text-muted">{formatRisk(item.probability)}</span>
      </p>

      <div className="flex items-center justify-end gap-2">
        {confirming ? (
          <>
            <span className="text-sm text-body">Delete this?</span>
            <button
              className="btn px-2.5 py-1.5 text-sm font-semibold text-caution hover:underline"
              onClick={() => onDelete(item.id)}
            >
              Delete
            </button>
            <button className="btn-quiet text-sm" onClick={() => setConfirming(false)}>
              Keep it
            </button>
          </>
        ) : (
          <>
            <button
              className="btn px-2.5 py-1.5 text-sm text-muted hover:text-caution"
              onClick={() => setConfirming(true)}
            >
              Remove
            </button>
            <Link to={routes.historyItem(item.id)} className="group" aria-label={`Open ${name}`}>
              <Arrow />
            </Link>
          </>
        )}
      </div>
    </li>
  );
}

/** Nothing saved at all: how saving works, and the three checks to start from. */
function EmptyAll() {
  return (
    <section className="surface rise mt-2 overflow-hidden p-7 sm:p-10" style={{ animationDelay: "80ms" }}>
      <h2 className="display text-[2rem] text-ink sm:text-[2.6rem]">Nothing saved yet.</h2>
      <p className="mt-3 max-w-[34rem] text-base leading-relaxed text-body">
        After a check, choose <span className="font-semibold text-ink">Save to my history</span> on
        the result screen. Saved checks collect here, newest first, so you can look back and
        see how things change.
      </p>

      <ul className="mt-8 border-t border-line">
        {DISEASES.map((d) => (
          <li key={d} className="[&:last-child>a]:border-b-0 [&:last-child>a]:pb-0">
            <Link
              to={routes.start(d)}
              className="group flex items-center justify-between gap-4 border-b border-line py-5"
            >
              <span className="display text-[1.5rem] text-ink sm:text-[1.8rem]">{CHECK_LINKS[d]}</span>
              <Arrow />
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** A filter is on and it matches nothing. */
function EmptyFiltered({ disease }: { disease: Disease }) {
  return (
    <div className="rise border-y border-line py-10">
      <p className="display text-[1.7rem] text-ink sm:text-[2rem]">
        No {MODULE_NAMES[disease].toLowerCase()}s saved yet.
      </p>
      <Link to={routes.start(disease)} className="btn-link mt-4 text-base">
        {CHECK_LINKS[disease]} →
      </Link>
    </div>
  );
}

export default function History() {
  const [page, setPage] = useState<AnalysisPage | null>(null);
  const [offset, setOffset] = useState(0);
  const [filter, setFilter] = useState<Disease | "">("");
  const [error, setError] = useState<string | null>(null);
  // Whether anything is saved at all, independent of the filter: the filters only make
  // sense once there is something to filter.
  const [anySaved, setAnySaved] = useState<boolean | null>(null);

  const load = useCallback(() => {
    setError(null);
    api.analyses
      .list({ limit: PAGE, offset, disease: filter || undefined })
      .then((p) => {
        setPage(p);
        if (!filter) setAnySaved(p.total > 0);
      })
      .catch((e) => setError(e.message));
  }, [offset, filter]);

  useEffect(load, [load]);

  async function remove(id: string) {
    try {
      await api.analyses.remove(id);
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not delete that entry.");
    }
  }

  if (error) return <ErrorBox error={error} onRetry={load} />;
  if (!page) return <Spinner label="Loading your history…" />;

  const lastPage = offset + PAGE >= page.total;
  const showFilters = anySaved !== false;

  return (
    <div>
      <div className="rise mb-10">
        <Link to={routes.home} className="btn-quiet -ml-3 mb-4 text-sm">
          ← Home
        </Link>
        <h1 className="display text-[2.7rem] text-ink sm:text-[4.1rem]">
          Your saved <em>checks.</em>
        </h1>
        {anySaved && (
          <p className="mt-4 text-lg text-body">
            {page.total} {page.total === 1 ? "check" : "checks"}
            {filter ? ` · ${MODULE_NAMES[filter].toLowerCase()}s` : ""}, newest first.
          </p>
        )}
      </div>

      {showFilters && (
        <div className="mb-8 flex flex-wrap items-center gap-2" role="group" aria-label="Show">
          {(["", ...DISEASES] as const).map((d) => {
            const on = filter === d;
            return (
              <button
                key={d || "all"}
                aria-pressed={on}
                className={`btn rounded-full border px-4 py-2 text-base ${
                  on
                    ? "border-accent bg-accent text-accent-fg"
                    : "border-line text-body hover:border-accent-line hover:text-ink"
                }`}
                onClick={() => {
                  setFilter(d);
                  setOffset(0);
                }}
              >
                {d ? MODULE_NAMES[d] : "All"}
              </button>
            );
          })}
        </div>
      )}

      {page.items.length === 0 ? (
        filter ? (
          <EmptyFiltered disease={filter} />
        ) : (
          <EmptyAll />
        )
      ) : (
        <>
          <ul className="border-t border-line">
            {page.items.map((item, i) => (
              <Row key={item.id} item={item} index={i} onDelete={remove} />
            ))}
          </ul>

          {page.total > PAGE && (
            <div className="mt-8 flex items-center gap-3 text-sm">
              <button
                className="btn-secondary rounded-full py-2"
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - PAGE))}
              >
                ← Newer
              </button>
              <span className="tnum text-muted">
                {offset + 1}–{Math.min(offset + PAGE, page.total)} of {page.total}
              </span>
              <button
                className="btn-secondary rounded-full py-2"
                disabled={lastPage}
                onClick={() => setOffset(offset + PAGE)}
              >
                Older →
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
