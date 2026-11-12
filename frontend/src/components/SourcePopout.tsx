import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

/**
 * "Source": where in the document a value was found.
 *
 * It pops out over the page rather than inside its row. The review cards clip their
 * overflow (for the rounded corners), so anything positioned inside them was cut off; a
 * portal to <body> with fixed positioning sits above every card instead.
 *
 * It stays for five seconds, then fades away. Hovering or focusing it holds it open, so
 * nobody loses it mid-read. It follows
 * its button while the page scrolls; Escape, a click elsewhere, or scrolling the button out
 * of view close it early.
 */
const SHOW_MS = 5000;
const EXIT_MS = 160;
const GAP = 8;
const EDGE = 16;
const WIDTH = 288;

type Phase = "closed" | "open" | "closing";

export function SourcePopout({
  page,
  rawText,
  note,
}: {
  page: number;
  rawText: string;
  note?: string | null;
}) {
  const btnRef = useRef<HTMLButtonElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const [phase, setPhase] = useState<Phase>("closed");
  const [pos, setPos] = useState<{ top: number; left: number; above: boolean }>({
    top: -9999,
    left: -9999,
    above: false,
  });

  const timer = useRef<number | undefined>(undefined);
  const remaining = useRef(SHOW_MS);
  const startedAt = useRef(0);

  const close = () => {
    window.clearTimeout(timer.current);
    setPhase((p) => (p === "open" ? "closing" : p));
  };
  const arm = () => {
    window.clearTimeout(timer.current);
    startedAt.current = Date.now();
    timer.current = window.setTimeout(close, remaining.current);
  };
  const hold = () => {
    window.clearTimeout(timer.current);
    remaining.current = Math.max(0, remaining.current - (Date.now() - startedAt.current));
  };

  const open = () => {
    remaining.current = SHOW_MS;
    setPhase("open");
  };

  // Start the countdown when it opens; finish unmounting after the exit animation.
  useEffect(() => {
    if (phase === "open") arm();
    if (phase === "closing") {
      const t = window.setTimeout(() => setPhase("closed"), EXIT_MS);
      return () => window.clearTimeout(t);
    }
    return () => window.clearTimeout(timer.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase]);

  // Place it under the button, right-aligned, kept inside the viewport; above if no room.
  const place = () => {
    if (!btnRef.current || !boxRef.current) return;
    const b = btnRef.current.getBoundingClientRect();
    if (b.bottom < 0 || b.top > window.innerHeight) {
      close(); // its button has scrolled out of view
      return;
    }
    const w = Math.min(WIDTH, window.innerWidth - EDGE * 2);
    const h = boxRef.current.offsetHeight;
    const left = Math.min(Math.max(b.right - w, EDGE), window.innerWidth - w - EDGE);
    const above = b.bottom + GAP + h > window.innerHeight - EDGE && b.top - GAP - h > EDGE;
    setPos({ top: above ? b.top - GAP - h : b.bottom + GAP, left, above });
  };

  useLayoutEffect(() => {
    if (phase === "open") place();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase]);

  // Dismiss on Escape, a click outside, scrolling or resizing.
  useEffect(() => {
    if (phase !== "open") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        close();
        btnRef.current?.focus();
      }
    };
    const onDown = (e: PointerEvent) => {
      const t = e.target as Node;
      if (!boxRef.current?.contains(t) && !btnRef.current?.contains(t)) close();
    };
    const onMove = () => place();
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onDown);
    window.addEventListener("scroll", onMove, true);
    window.addEventListener("resize", onMove);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onDown);
      window.removeEventListener("scroll", onMove, true);
      window.removeEventListener("resize", onMove);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase]);

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        className="text-xs text-muted underline-offset-4 hover:text-ink hover:underline"
        aria-expanded={phase === "open"}
        onClick={() => (phase === "open" ? close() : open())}
      >
        Source
      </button>

      {phase !== "closed" &&
        createPortal(
          <div
            ref={boxRef}
            role="dialog"
            aria-label="Where this value was found"
            data-phase={phase}
            data-above={pos.above || undefined}
            className="popout fixed z-50 overflow-hidden rounded-xl border border-line bg-field text-xs shadow-lift"
            style={{ top: pos.top, left: pos.left, width: Math.min(WIDTH, window.innerWidth - EDGE * 2) }}
            onMouseEnter={hold}
            onMouseLeave={arm}
            onFocus={hold}
            onBlur={arm}
          >
            <div className="p-4">
              <p className="font-medium text-ink">Found on page {page}</p>
              <p className="mt-2 break-words rounded-md bg-hairline px-2.5 py-2 font-mono text-2xs text-body">
                “{rawText}”
              </p>
              {note && <p className="mt-2.5 text-muted">{note}</p>}
            </div>
          </div>,
          document.body,
        )}
    </>
  );
}
