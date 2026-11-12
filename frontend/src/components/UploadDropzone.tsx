import { useRef, useState } from "react";

/**
 * The upload surface.
 *
 * Takes a PDF, a scanned PDF, or a photo of the report. Photos and scans are read with text
 * recognition on the server, which is slower than reading a PDF's text and can misread a
 * character, so the busy state says so and the review screen marks every value for checking.
 *
 * On a phone the camera is the natural source, so a second control opens it directly. It is
 * shown only on touch screens: on a desktop it would just be a second file picker.
 */
type Kind = "pdf" | "photo";

const IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"];
const IMAGE_EXT = /\.(jpe?g|png|webp)$/i;

function kindOf(file: File): Kind | "heic" | null {
  const name = file.name.toLowerCase();
  if (file.type === "application/pdf" || name.endsWith(".pdf")) return "pdf";
  if (IMAGE_TYPES.includes(file.type) || IMAGE_EXT.test(name)) return "photo";
  if (file.type === "image/heic" || file.type === "image/heif" || /\.hei[cf]$/.test(name))
    return "heic";
  return null;
}

export function UploadDropzone({
  onFile,
  busy,
  disabled,
}: {
  onFile: (file: File) => void;
  busy?: boolean;
  disabled?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const cameraRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [kind, setKind] = useState<Kind>("pdf");
  const [localError, setLocalError] = useState<string | null>(null);

  const handle = (file: File | undefined) => {
    setLocalError(null);
    if (!file) return;
    const k = kindOf(file);
    if (k === "heic") {
      setLocalError(
        "iPhone HEIC photos can't be read yet. Take the photo with the camera set to " +
          "“Most Compatible”, or upload a screenshot or JPG of the report instead.",
      );
      return;
    }
    if (!k) {
      setLocalError("That file type can't be read. Upload a PDF, or a photo of the report (JPG or PNG).");
      return;
    }
    setKind(k);
    onFile(file);
  };

  const interactive = !busy && !disabled;

  return (
    <div>
      <div
        role="button"
        tabIndex={interactive ? 0 : -1}
        aria-disabled={!interactive}
        aria-label="Upload your report: a PDF, or a photo or scan"
        aria-busy={busy || undefined}
        onClick={() => interactive && inputRef.current?.click()}
        onKeyDown={(e) => {
          if (interactive && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (interactive) setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          if (interactive) handle(e.dataTransfer.files?.[0]);
        }}
        // `.surface` inverts the ground against the page in both themes and re-points every
        // token inside it; `.dropzone` softens that ground to charcoal in light mode.
        className={`surface dropzone flex flex-col items-center justify-center rounded-2xl
          border-2 border-dashed px-6 py-16 text-center transition-all duration-200
          focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-4
          focus-visible:outline-accent
          ${over ? "border-accent" : "border-accent-line hover:border-accent"}
          ${interactive ? "cursor-pointer" : "cursor-default opacity-70"}`}
      >
        {busy ? (
          <>
            <span className="h-7 w-7 animate-spin rounded-full border-2 border-line border-t-accent" />
            <p className="mt-5 text-base font-medium text-ink" aria-live="polite">
              {kind === "photo" ? "Reading your photo…" : "Reading your report…"}
            </p>
            <p className="mt-1.5 max-w-xs text-sm text-muted">
              {kind === "photo"
                ? "Photos are read with text recognition, which takes a little longer. Usually under half a minute."
                : "This takes a moment."}
            </p>
          </>
        ) : (
          <>
            <DocumentIcon />
            <p className="mt-5 text-lg font-semibold text-ink">Upload your report</p>
            <p className="mt-1.5 text-sm text-muted">PDF, or a photo or scan (JPG, PNG)</p>
            {/* "Drag & drop" means nothing on a phone, where there is nothing to drag. */}
            <p className="mt-5 text-sm text-body [@media(pointer:coarse)]:hidden">
              Drag &amp; drop, or{" "}
              <span className="font-medium text-accent underline underline-offset-4">
                browse
              </span>
            </p>
            <p className="mt-5 hidden text-sm font-medium text-accent underline underline-offset-4 [@media(pointer:coarse)]:block">
              Tap to choose a file
            </p>
          </>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf,image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
          className="hidden"
          onChange={(e) => {
            handle(e.target.files?.[0]);
            e.target.value = ""; // choosing the same file again should still upload
          }}
        />
      </div>

      {/* Touch screens only: on a phone the camera is the quickest way in. */}
      <div className="mt-3 hidden [@media(pointer:coarse)]:block">
        <button
          type="button"
          className="btn-secondary w-full py-3"
          disabled={!interactive}
          onClick={() => cameraRef.current?.click()}
        >
          <CameraIcon />
          Take a photo of your report
        </button>
        <input
          ref={cameraRef}
          type="file"
          accept="image/*"
          capture="environment"
          className="hidden"
          onChange={(e) => {
            handle(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>

      {localError && (
        <p
          role="alert"
          className="mt-3 rounded-lg border border-attention-line bg-attention-soft px-4 py-3 text-sm text-body"
        >
          {localError}
        </p>
      )}
    </div>
  );
}

function DocumentIcon() {
  return (
    <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"
         className="text-accent" aria-hidden>
      <path d="M14 2.8H7.2a2 2 0 0 0-2 2v14.4a2 2 0 0 0 2 2h9.6a2 2 0 0 0 2-2V7.6Z" />
      <path d="M14 2.8v4.8h4.8" />
      <path d="M8.8 12.4h6.4M8.8 15.6h6.4M8.8 9.2h2.4" />
    </svg>
  );
}

function CameraIcon() {
  return (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M3.5 8.4a2 2 0 0 1 2-2h2.2l1.5-2.2h5.6l1.5 2.2h2.2a2 2 0 0 1 2 2v9.4a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2Z" />
      <circle cx="12" cy="12.6" r="3.6" />
    </svg>
  );
}
