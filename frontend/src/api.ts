import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { Command } from "./types";

// `mlteam ui` opens the page with the key after the #, which no browser sends to a server. It is
// kept for this address only, so that other tabs and reloads work, and taken out of the address.
const KEPT = "mlteam-key";

export function takeKey(): void {
  const found = /^#key=([\w-]+)$/.exec(window.location.hash);
  if (!found?.[1]) return;
  localStorage.setItem(KEPT, found[1]);
  window.history.replaceState(null, "", window.location.pathname + window.location.search);
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly code: number,
  ) {
    super(message);
  }
}

async function ask<T>(path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "X-Mlteam-Key": localStorage.getItem(KEPT) ?? "" };
  const init: RequestInit = { headers };
  if (body !== undefined) {
    init.method = "POST";
    init.body = JSON.stringify(body);
    headers["Content-Type"] = "application/json";
  }
  let reply: Response;
  try {
    reply = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError("The dashboard's server does not answer. Start it again with mlteam ui.", 0);
  }
  const said: unknown = await reply.json().catch(() => null);
  if (!reply.ok) {
    const error = said && typeof said === "object" && "error" in said ? String(said.error) : null;
    throw new ApiError(error ?? `The dashboard's server failed (${reply.status}).`, reply.status);
  }
  return said as T;
}

// How often a page asks again, in ms: soon while something runs, and now and then otherwise. The
// server's settings say how soon (`setPace`).
const pace = { soon: 3_000, later: 20_000 };
export type Pace = keyof typeof pace | false;

export function setPace(soon_s: number, later_s: number): void {
  pace.soon = 1_000 * soon_s;
  pace.later = 1_000 * later_s;
}

export function useApi<T>(
  path: string | null,
  every: Pace | ((data: T | undefined) => Pace) = "later",
) {
  return useQuery<T, ApiError>({
    queryKey: [path],
    queryFn: () => ask<T>(path as string),
    enabled: path !== null,
    refetchInterval: (query) => {
      const asked = typeof every === "function" ? every(query.state.data) : every;
      return asked && pace[asked];
    },
  });
}

/** Sends one order. Afterwards everything that is shown is asked for again. */
export function useOrder<T = { said: string } | Command>() {
  const client = useQueryClient();
  return useMutation<T, ApiError, { path: string; body: unknown }>({
    mutationFn: ({ path, body }) => ask<T>(path, body),
    onSettled: () => client.invalidateQueries(),
  });
}
