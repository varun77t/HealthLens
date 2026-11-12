import { useEffect, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import { Disclosure, Note, PageHead, TextField } from "../components/Chrome";
import * as routes from "../lib/routes";
import type { SessionSummary } from "../types";

const MIN_PASSWORD = 10;

function when(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

/** "Chrome on Windows" from a user-agent string, or nothing rather than a guess. */
function describeBrowser(ua: string | null): string {
  if (!ua) return "Unknown browser";
  const browser =
    /Edg\//.test(ua) ? "Edge"
    : /OPR\//.test(ua) ? "Opera"
    : /Firefox\//.test(ua) ? "Firefox"
    : /Chrome\//.test(ua) ? "Chrome"
    : /Safari\//.test(ua) ? "Safari"
    : null;
  const platform =
    /Windows/.test(ua) ? "Windows"
    : /Android/.test(ua) ? "Android"
    : /iPhone|iPad/.test(ua) ? "iOS"
    : /Mac OS X/.test(ua) ? "macOS"
    : /Linux/.test(ua) ? "Linux"
    : null;
  if (browser && platform) return `${browser} on ${platform}`;
  return browser ?? platform ?? "Unknown browser";
}

export default function Account() {
  const { user, refresh, signOut } = useAuth();
  const nav = useNavigate();

  const [sessions, setSessions] = useState<SessionSummary[] | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [changing, setChanging] = useState(false);

  const [deletePassword, setDeletePassword] = useState("");
  const [deleting, setDeleting] = useState(false);

  async function loadSessions() {
    try {
      setSessions(await api.auth.sessions());
    } catch {
      setSessions([]);
    }
  }

  useEffect(() => {
    void loadSessions();
  }, []);

  async function changePassword(event: FormEvent) {
    event.preventDefault();
    setChanging(true);
    setError(null);
    setMessage(null);
    try {
      const r = await api.auth.changePassword(currentPassword, newPassword);
      setMessage(r.message);
      setCurrentPassword("");
      setNewPassword("");
      await loadSessions();
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not change the password.");
    } finally {
      setChanging(false);
    }
  }

  async function signOutOthers() {
    setError(null);
    try {
      const r = await api.auth.signOutEverywhereElse();
      setMessage(r.message);
      await loadSessions();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not sign out the other browsers.");
    }
  }

  async function deleteAccount(event: FormEvent) {
    event.preventDefault();
    setDeleting(true);
    setError(null);
    try {
      await api.auth.deleteAccount(deletePassword);
      await refresh();
      nav("/", { replace: true });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not delete the account.");
      setDeleting(false);
    }
  }

  if (!user) return null;

  return (
    <>
      <PageHead
        eyebrow="Account"
        title={user.greeting_name}
        lead={user.email}
        back={{ to: routes.home, label: "Home" }}
      />

      {message && (
        <div className="mb-6">
          <Note tone="attention">{message}</Note>
        </div>
      )}
      {error && (
        <div className="mb-6">
          <Note tone="caution">{error}</Note>
        </div>
      )}

      <div className="space-y-4">
        <div className="surface p-6">
          <h2 className="text-sm font-semibold text-ink">Where you're signed in</h2>
          <ul className="mt-3 divide-y divide-line text-sm">
            {(sessions ?? []).map((s) => (
              <li
                key={s.id}
                className="flex flex-col gap-1 py-3 sm:flex-row sm:items-center sm:justify-between sm:gap-4"
              >
                <span className="flex flex-wrap items-center gap-2 text-ink">
                  {describeBrowser(s.user_agent)}
                  {s.current && <span className="pill bg-hairline text-muted">This browser</span>}
                </span>
                <span className="text-xs text-muted">Last used {when(s.last_seen_at)}</span>
              </li>
            ))}
            {sessions?.length === 0 && <li className="py-3 text-muted">None.</li>}
          </ul>
          {(sessions?.length ?? 0) > 1 && (
            <button className="btn-secondary mt-5 py-2 text-xs" onClick={signOutOthers}>
              Sign out every other browser
            </button>
          )}
        </div>

        <Disclosure summary="Change your password">
          <form className="max-w-sm space-y-5" onSubmit={changePassword}>
            <TextField
              label="Current password"
              type="password"
              value={currentPassword}
              onChange={setCurrentPassword}
              autoComplete="current-password"
              required
            />
            <TextField
              label="New password"
              type="password"
              value={newPassword}
              onChange={setNewPassword}
              autoComplete="new-password"
              required
              hint={`At least ${MIN_PASSWORD} characters. Every other browser will be signed out.`}
            />
            <button
              className="btn-primary"
              type="submit"
              disabled={changing || newPassword.length < MIN_PASSWORD}
            >
              {changing ? "Saving…" : "Change password"}
            </button>
          </form>
        </Disclosure>

        <Disclosure summary="Delete this account">
          <form className="max-w-sm space-y-5" onSubmit={deleteAccount}>
            <Note tone="caution">
              This deletes your account, every signed-in browser, and everything saved to it.
              It cannot be undone.
            </Note>
            <TextField
              label="Confirm your password"
              type="password"
              value={deletePassword}
              onChange={setDeletePassword}
              autoComplete="current-password"
              required
            />
            <button
              className="btn-secondary text-caution-line"
              type="submit"
              disabled={deleting || deletePassword.length === 0}
            >
              {deleting ? "Deleting…" : "Delete my account"}
            </button>
          </form>
        </Disclosure>
      </div>

      <div className="mt-10 border-t border-line pt-6">
        <button
          className="btn-secondary"
          onClick={async () => {
            await signOut();
            nav("/", { replace: true });
          }}
        >
          Sign out
        </button>
      </div>
    </>
  );
}
