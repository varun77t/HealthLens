import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Note, TextField } from "./Chrome";
import * as routes from "../lib/routes";
import type { Disease, SourceKind } from "../types";

/**
 * Saving is a separate, explicit act, in two pieces so the page can place them apart.
 *
 * `SaveButton` sits in the result's action row and keeps that row's height whatever state it
 * is in: "Save to my history", then "Saved · View" once done. `SaveForm` opens full width
 * below the row, so opening it never pushes the other buttons around.
 *
 * The inputs are what get sent. The server re-runs the model and stores its own answer, so
 * a saved entry is a result the model produced, not a number this page reported.
 */
export function SaveButton({
  open,
  savedId,
  onOpen,
}: {
  open: boolean;
  savedId: string | null;
  onOpen: () => void;
}) {
  if (savedId) {
    return (
      <Link to={routes.historyItem(savedId)} className="btn-secondary">
        <CheckIcon />
        Saved · View
      </Link>
    );
  }
  return (
    <button
      className="btn-secondary"
      onClick={onOpen}
      aria-expanded={open}
      aria-controls="save-form"
      disabled={open}
    >
      Save to my history
    </button>
  );
}

export function SaveForm({
  disease,
  features,
  sourceKind,
  sourceDocument,
  onSaved,
  onCancel,
}: {
  disease: Disease;
  features: Record<string, number | null>;
  sourceKind: SourceKind;
  sourceDocument: string | null;
  onSaved: (id: string) => void;
  onCancel: () => void;
}) {
  const [label, setLabel] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function save() {
    setBusy(true);
    setError(null);
    try {
      const saved = await api.analyses.save({
        disease,
        features,
        source_kind: sourceKind,
        source_document: sourceDocument,
        label: label.trim() || null,
      });
      onSaved(saved.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save this analysis.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div id="save-form" className="surface mt-6 p-6">
      <h3 className="text-base font-semibold text-ink">Save to my history</h3>

      <div className="mt-4 max-w-md">
        <TextField
          label="Name (optional)"
          value={label}
          onChange={setLabel}
          placeholder="e.g. March check-up"
          hint="So you can find it again later."
          autoFocus
        />
      </div>

      {error && (
        <div className="mt-4">
          <Note tone="caution">{error}</Note>
        </div>
      )}

      <div className="mt-5 flex flex-wrap gap-3">
        <button className="btn-primary" onClick={save} disabled={busy}>
          {busy ? "Saving…" : "Save"}
        </button>
        <button className="btn-quiet" onClick={onCancel} disabled={busy}>
          Cancel
        </button>
      </div>
    </div>
  );
}

function CheckIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="m5 12.5 4.5 4.5L19 7.5" />
    </svg>
  );
}
