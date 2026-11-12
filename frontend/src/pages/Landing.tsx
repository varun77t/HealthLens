import { Link } from "react-router-dom";
import { useAuth } from "../auth";
import { PublicLayout } from "../components/Chrome";
import DnaHelix from "../components/DnaHelix";
import * as routes from "../lib/routes";

/**
 * The first screen anyone sees.
 *
 * Written for someone who has never used the thing and does not care how it works. No
 * jargon: not "model", not "dataset", not "estimate", not "assessment".
 *
 * A headline, a sentence, two buttons, and nothing below them. The headline is set in the
 * editorial serif with the promise in italic, the only italic on the page. Creating an
 * account leads because a first-time visitor is the person this page is for; a returning
 * one finds Sign in right beside it. Someone already signed in gets one button instead,
 * back to their dashboard: offering "Sign in" to a signed-in person reads as if they had
 * been logged out.
 */
function Arrow() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className="transition-transform duration-300 group-hover:translate-x-0.5"
    >
      <path d="M5 12h14M13 6l6 6-6 6" />
    </svg>
  );
}

export default function Landing() {
  const { user } = useAuth();
  const pill = "group rounded-full px-6 py-3 text-base";

  return (
    <PublicLayout>
      <section className="grid gap-2 py-10 sm:py-16 lg:min-h-[calc(100dvh-8rem)] lg:grid-cols-[minmax(0,1.3fr)_minmax(0,0.7fr)] lg:items-center lg:gap-8 lg:py-6">
        <div>
          <h1 className="display text-[2.6rem] text-ink sm:text-6xl lg:text-[4.1rem] lg:leading-[1.06]">
            <span className="lg:whitespace-nowrap">Your health results,</span>
            <br />
            <em className="inline-block pb-[0.06em]">explained simply.</em>
          </h1>

          <p className="mt-6 max-w-[31rem] text-lg leading-relaxed text-body sm:text-xl">
            Upload a lab report or a photo of it, and see what stands out in everyday
            language.
          </p>

          <div className="mt-9 flex flex-wrap items-center gap-3">
            {user ? (
              <Link to={routes.home} className={`btn-primary ${pill}`}>
                Go to my dashboard <Arrow />
              </Link>
            ) : (
              <>
                <Link to={routes.SIGN_UP} className={`btn-primary ${pill}`}>
                  Create an account <Arrow />
                </Link>
                <Link to={routes.SIGN_IN} className={`btn-secondary ${pill}`}>
                  Sign in
                </Link>
              </>
            )}
          </div>
        </div>

        <DnaHelix className="-mx-2 h-[21rem] sm:h-[26rem] lg:-mr-4 lg:ml-0 lg:h-[36rem]" />
      </section>
    </PublicLayout>
  );
}
