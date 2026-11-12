import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import { ErrorBox, Spinner } from "../components/Chrome";
import { picture } from "../lib/routes";
import type { Disease, ModelSummary } from "../types";

/**
 * Choosing what to check.
 *
 * Three full-width rows rather than three equal cards: a large serif title per check and a
 * line drawing of the organ that redraws itself on hover. The rows rise in one after another on arrival (CSS, off under reduced motion).
 */

const MODULES: { disease: Disease; title: ReactNode; art: ReactNode }[] = [
  {
    disease: "heart",
    title: (
      <>
        Check your heart
      </>
    ),
    art: (
      <>
        <path d="M48 80S14 60 14 36a17 17 0 0 1 34-6 17 17 0 0 1 34 6c0 24-34 44-34 44Z" />
        <path d="M18 46h16l6-10 9 20 6-10h23" />
      </>
    ),
  },
  {
    disease: "kidney",
    title: (
      <>
        Check your kidneys
      </>
    ),
    art: (
      <>
        <path d="M60 14c-14 0-26 14-26 32s12 32 26 32c9 0 14-6 14-13 0-7-6-10-6-17s6-10 6-17c0-7-5-17-14-17Z" />
        <path d="M47 46H34c-8 0-12 6-12 13v23" />
      </>
    ),
  },
  {
    disease: "diabetes",
    title: (
      <>
        Check your blood sugar
      </>
    ),
    art: (
      <>
        <path d="M48 12S24 39 24 57a24 24 0 0 0 48 0C72 39 48 12 48 12Z" />
        <path d="M37 59a11 11 0 0 0 10 11" />
      </>
    ),
  },
];

export default function Dashboard() {
  const { user } = useAuth();
  const [models, setModels] = useState<ModelSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    setModels(null);
    api.models().then(setModels).catch((e) => setError(e.message));
  };
  useEffect(load, []);

  if (error) return <ErrorBox error={error} onRetry={load} />;
  if (!models) return <Spinner label="Getting things ready…" />;

  const available = new Set(models.map((m) => m.disease));
  const shown = MODULES.filter((m) => available.has(m.disease));

  return (
    <div>
      <div className="rise mb-12">
        <p className="eyebrow mb-3">Welcome back{user ? `, ${user.greeting_name}` : ""}</p>
        <h1 className="display text-[2.7rem] text-ink sm:text-[4.1rem]">
          What would you like <em>to check today?</em>
        </h1>
      </div>

      <ol className="border-t border-line">
        {shown.map((m, i) => (
          <li key={m.disease} className="rise" style={{ animationDelay: `${120 + i * 80}ms` }}>
            <Link
              to={`/app/${m.disease}`}
              className="invert-on-hover group grid grid-cols-[2rem_minmax(0,1fr)_2.25rem]
                         items-center gap-3 border-b border-line px-3 py-6
                         hover:rounded-2xl focus-visible:rounded-2xl
                         sm:grid-cols-[3.5rem_minmax(0,1fr)_6rem_2.5rem] sm:gap-5 sm:px-5
                         sm:py-8"
            >
              <span className="tnum text-sm font-medium text-muted">
                {String(i + 1).padStart(2, "0")}
              </span>

              <span className="display min-w-0 text-[1.8rem] text-ink sm:text-[2.45rem]">
                {m.title}
              </span>

              <svg
                viewBox="0 0 96 96"
                aria-hidden
                className="row-art hidden h-24 w-24 justify-self-end text-ink sm:block"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                {m.art}
              </svg>

              <span
                aria-hidden
                className="flex h-9 w-9 items-center justify-center rounded-full border border-ink
                           text-ink transition-all duration-200 group-hover:translate-x-1
                           sm:h-10 sm:w-10"
              >
                →
              </span>
            </Link>
          </li>
        ))}
      </ol>

      <Link
        to={picture}
        className="invert-on-hover rise group mt-10 grid grid-cols-[minmax(0,1fr)_2.25rem] items-center
                   gap-3 rounded-2xl border border-line px-5 py-6 sm:grid-cols-[minmax(0,1fr)_6rem_2.5rem]
                   sm:gap-5 sm:px-7 sm:py-7"
        style={{ animationDelay: `${120 + shown.length * 80}ms` }}
      >
        <span className="min-w-0">
          <span className="eyebrow mb-1 block">All three together</span>
          <span className="display block text-[1.8rem] text-ink sm:text-[2.45rem]">
            See your health picture
          </span>
        </span>
        <svg
          viewBox="0 0 96 96"
          aria-hidden
          className="row-art hidden h-20 w-20 justify-self-end text-ink sm:block"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.2"
        >
          <circle cx="36" cy="40" r="20" />
          <circle cx="60" cy="40" r="20" />
          <circle cx="48" cy="61" r="20" />
        </svg>
        <span
          aria-hidden
          className="flex h-9 w-9 items-center justify-center rounded-full border border-ink text-ink
                     transition-all duration-200 group-hover:translate-x-1 sm:h-10 sm:w-10"
        >
          →
        </span>
      </Link>
    </div>
  );
}
